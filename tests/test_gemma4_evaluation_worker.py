"""Production generation/serialization and launch-sharding regression checks."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from test_gemma4_spectral_evaluation import tiny_gemma, cells

FOLDER = Path(__file__).parents[1] / 'scripts/loopscope/gemma4_extension'
sys.path.insert(0, str(FOLDER))

def load(name):
    spec = importlib.util.spec_from_file_location('g4e_' + name, FOLDER / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

worker = load('evaluation_worker')
entry = load('evaluation_entry')


def test_topology_and_bounded_packing():
    for rank in range(16):
        assert entry.node_binding(dict(RANK=str(rank), LOCAL_RANK=str(rank % 8),
            WORLD_SIZE='16', LOCAL_WORLD_SIZE='8')) == (rank // 8, rank % 8 == 0)
    assert entry.packing_candidates(15 * 1024**3, 80 * 1024**3) == [2, 4]
    assert entry.packing_candidates(35 * 1024**3, 80 * 1024**3) == []
    rows = [{'identity': str(i)} for i in range(2143)]
    pairs = worker.pairs(rows, cells())
    assert len(pairs) == 38574
    assignments = [[p[0] for p in pairs if p[0] % 64 == w] for w in range(64)]
    assert sorted(i for shard in assignments for i in shard) == list(range(38574))


@pytest.mark.parametrize('name', ['Native', 'F3'])
def test_complete_generate_pair_cpu(tiny_gemma, monkeypatch, tmp_path, name):
    import torch
    model = tiny_gemma
    ids = torch.tensor([[3, 4, 5, 6, 7, 8]])
    # Real tiny model/cache/spectral path; replace GPU accounting and token selection only.
    # A deterministic head forces one cached decode followed by an accepted EOS.
    original_head = model.lm_head.forward
    def head(hidden):
        logits = original_head(hidden)
        logits = torch.zeros_like(logits)
        # logits_to_keep=1 means the head always sees one row: track calls per generation.
        head.calls += 1
        logits[..., 3 if head.calls == 1 else 50] = 10
        return logits
    head.calls = 0
    monkeypatch.setattr(model.lm_head, 'forward', head)
    monkeypatch.setattr(worker, 'render', lambda *a, **k: ids)
    monkeypatch.setattr(worker, 'memory', lambda torch: {'peak_allocated_bytes': 0, 'peak_reserved_bytes': 0})
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    tokenizer = SimpleNamespace(all_special_ids=[0, 1, 50], decode=lambda tokens, **kw: 'Final answer: (A)')
    cell = next(c for c in cells() if c['group_id'] == name)
    row = {'identity': 'fixture', 'benchmark': 'logiqa2', 'stratum': 'fixture', 'user_message': 'Fixture (A) yes (B) no'}
    original_forward = model.forward
    result = worker.generate_pair(model, tokenizer, row, cell, 17, 0, {'mode': 'test'})
    assert result['generated_ids'] == [3, 50]
    assert result['stop_reason'] == 'eos' and not result['truncated']
    assert result['lifecycle']['prefill_count'] == result['lifecycle']['decode_count'] == 1
    assert result['target_gold_loaded'] is False and model.forward == original_forward
    if name == 'F3':
        assert result['spectral']['bank_released']
        assert result['spectral']['decode_refits'] == 0
    out = tmp_path / 'records'
    out.mkdir()
    worker.write_json(out / '000000.json', result)
    prior, invalid = worker.prior_pairs([tmp_path], [(0, cell, row)], 17)
    assert set(prior) == {0} and not invalid
    reread = json.loads((out / '000000.json').read_text())
    assert worker.validate_record(reread, row, cell, 17, 0) == result
    reread['generated_ids'] = [1, 3, 50]
    with pytest.raises(ValueError, match='past EOS'):
        worker.validate_record(reread, row, cell, 17, 0)


def test_forced_steps_stash_and_shared_output_cpu(tiny_gemma, monkeypatch):
    import torch
    monkeypatch.setattr(worker, 'memory', lambda torch: {'peak_allocated_bytes': 0, 'peak_reserved_bytes': 0})
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    tokenizer = SimpleNamespace(all_special_ids=[0, 1, 50], encode=lambda *a, **k: [9])
    ids = torch.tensor([[3, 4, 5, 6, 7, 8]])
    cell = next(c for c in cells() if c['group_id'] == 'F3')
    report, logits = worker.forced_steps(tiny_gemma, tokenizer, ids, cell, 17, 3,
                                        'fixture_stash', check_cache=True)
    assert len(logits) == len(report['cache_checks']) == 3
    assert report['measured_cache_tokens'] == 8
    assert report['spectral']['decode_refits'] == 0
    assert report['spectral']['bank_released']


def test_native_greedy_matches_transformers_cpu(tiny_gemma):
    import torch
    ids = torch.tensor([[3, 4, 5, 6, 7, 8]])
    with torch.inference_mode():
        expected = tiny_gemma.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
            do_sample=False, max_new_tokens=8, eos_token_id=[1, 106, 50], pad_token_id=0,
            suppress_tokens=None, use_cache=True)
    actual = worker.greedy_generate(tiny_gemma, ids, max_new_tokens=8)
    assert actual['generated_ids'] == expected[0, ids.shape[1]:].tolist()
