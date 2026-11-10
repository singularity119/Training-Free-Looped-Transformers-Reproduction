"""Critical-path preparation checks; synthetic data only, no model or gold IO."""
from collections import Counter
from contextlib import redirect_stdout
import copy
import io
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tflt.loopscope import phase13_gpqa_retest as retest
from tflt.loopscope.phase11_runtime import Phase11Runtime, validate_calls
from tflt.loopscope.phase13_runtime import Phase13Runtime

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / '.planning/phase13/gpqa_retest_20261104'


def contract():
    return retest.load_contract(CONTRACT / 'plan_manifest.json', CONTRACT / 'prompt_v1.txt')


def script_module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts/loopscope' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_row(index=0):
    return dict(identity=retest.GPQA_ID_PREFIX + str(index), source_index=index,
                task='gpqa_main', question='Synthetic question {with braces}?',
                choices=['option C', 'option A', 'option D', 'option B'],
                choice_labels=list('ABCD'), prompt='synthetic chat ' + str(index),
                input_ids=[100 + index, 71, 72])


def raw_record(row, group='Native', truncated=False):
    tokens = [17] * 8192 if truncated else [17, 151645]
    return dict(identity=row['identity'], source_index=row['source_index'], group_id=group,
                status='OK', target_gold_loaded=False, prompt=row['prompt'],
                input_token_ids=row['input_ids'], generated_token_ids=tokens,
                generated_token_count=len(tokens), raw_completion='synthetic unresolved text',
                end_reason='length_limit' if truncated else 'eos')


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        self.calls.append((copy.deepcopy(messages), tokenize, add_generation_prompt))
        text = '<user>' + messages[0]['content'] + '</user><assistant>'
        return self.encode(text, add_special_tokens=False) if tokenize else text

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return [ord(c) for c in text]


class ContractAndInputTests(unittest.TestCase):
    def test_worker_jsonl_keeps_unicode_line_separator_inside_strings(self):
        worker = script_module('phase13_gpqa_retest_worker')
        rows = [synthetic_row(0), synthetic_row(1)]
        rows[0]['choices'][0] = 'choice before\u2028after'
        rows[0]['prompt'] = 'prompt before\u2028after'
        with tempfile.TemporaryDirectory() as tmp:
            inputs = Path(tmp) / 'panel.jsonl'
            inputs.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
                              encoding='utf-8')
            args = SimpleNamespace(manifest=CONTRACT / 'plan_manifest.json',
                prompt_template=CONTRACT / 'prompt_v1.txt', model_source='exact_snapshot',
                inputs=inputs, pairs=None, wave=1, world_size=48, rank=0, execute=False)
            with patch.object(worker, 'assignments', wraps=worker.assignments) as assign, redirect_stdout(io.StringIO()):
                worker.run(args)
            self.assertEqual(assign.call_args.args[0], rows)

    def test_explicit_oss_contract_preserves_unverified_revision_in_all_cells(self):
        manifest = contract()
        manifest.update(model_source='existing_phase13_oss', model_dir=retest.LEGACY_MODEL_DIR,
                        revision=retest.OSS_REVISION, tokenizer_revision=retest.OSS_REVISION)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'manifest.json'
            path.write_text(json.dumps(manifest))
            loaded = retest.load_contract(path, CONTRACT / 'prompt_v1.txt')
            for cell in retest.cells(loaded).values():
                self.assertEqual(cell['revision'], retest.OSS_REVISION)
                self.assertEqual(cell['tokenizer_revision'], retest.OSS_REVISION)
            manifest['revision'] = retest.REVISION
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'frozen contract'):
                retest.load_contract(path, CONTRACT / 'prompt_v1.txt')

    def test_direct_full_admission_is_explicit_and_keeps_authorized_packing(self):
        start = script_module('phase13_gpqa_retest_start')
        config = json.loads((CONTRACT / 'preparation/runtime_config.preview.json').read_text())
        config.update(mode='formal', max_new_tokens=8192, packing=6, active_gpu_indices=list(range(8)))
        with self.assertRaisesRegex(ValueError, 'preflight'):
            start.validate_config(config)
        config.update(formal_admission='user_authorized_direct_full',
                      authorization_reference='HANDOFF_FULL.md',
                      admission_reason='User explicitly chose direct full with six workers per A100')
        start.validate_config(config)
        self.assertIsNone(config['preflight_evidence'])
        self.assertIsNone(config['packing_evidence'])
        config['packing'] = 4
        with self.assertRaisesRegex(ValueError, 'six workers'):
            start.validate_config(config)

    def test_existing_oss_checks_files_without_inventing_snapshot_receipt(self):
        worker = script_module('phase13_gpqa_retest_worker')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = {
                'config.json': dict(model_type='qwen3', num_hidden_layers=36, hidden_size=2560,
                                    max_position_embeddings=retest.MAX_LENGTH, rope_scaling=None),
                'model.safetensors.index.json': {'weight_map': {'synthetic.weight': 'model-1.safetensors'}},
                'generation_config.json': {'eos_token_id': retest.EOS_IDS},
                'tokenizer.json': {}, 'tokenizer_config.json': {}}
            for name, value in metadata.items():
                (root / name).write_text(json.dumps(value))
            (root / 'model-1.safetensors').write_bytes(b'synthetic fixture only')
            with self.assertRaisesRegex(ValueError, 'path differs'):
                worker.verify_snapshot(root, 'existing_phase13_oss')
            with patch.object(worker, 'LEGACY_MODEL_DIR', str(root)):
                actual = worker.verify_snapshot(root, 'existing_phase13_oss')
                self.assertEqual(actual['revision'], retest.OSS_REVISION)
                self.assertEqual(actual['tokenizer_revision'], retest.OSS_REVISION)
                self.assertFalse(actual['revision_verified'])
                self.assertFalse((root / 'provenance.json').exists())
                (root / 'model-1.safetensors').unlink()
                with self.assertRaisesRegex(ValueError, 'file missing'):
                    worker.verify_snapshot(root, 'existing_phase13_oss')
            with self.assertRaises(FileNotFoundError):
                worker.verify_snapshot(root)

    def test_full_membership_shards_and_routes(self):
        manifest = contract()
        configured = retest.cells(manifest)
        self.assertEqual(len(configured), 18)
        self.assertFalse(any('lag' in name for name in configured))
        self.assertEqual(list(configured)[:6], ['Native', 'LoopK2', 'C2', 'A', 'B', 'B-MN'])
        rows = [synthetic_row(i) for i in range(448)]
        all_pairs = []
        for wave, count in ((1, 2688), (2, 5376)):
            pairs = [(row['source_index'], group) for rank in range(32)
                     for row, group in retest.assignments(rows, manifest, wave, 32, rank)]
            self.assertEqual(len(pairs), count)
            self.assertEqual(len(set(pairs)), count)
            self.assertTrue(all(n == 448 for n in Counter(g for _, g in pairs).values()))
            all_pairs.extend(pairs)
        self.assertEqual(len(set(all_pairs)), 8064)
        for group, cell in configured.items():
            runtime = retest.make_runtime(cell)
            if cell['policy'] in ('native', 'loop'):
                self.assertIsNone(runtime)
            elif cell['policy'] in ('fixed_t0', 'current_t'):
                self.assertIsInstance(runtime, Phase11Runtime)
                self.assertEqual((runtime.k, runtime.strength), (cell['k'], cell['strength']))
            else:
                self.assertIsInstance(runtime, Phase13Runtime)
                self.assertEqual(runtime.arm, group)
            if group == 'Native':
                with self.assertRaisesRegex(ValueError, 'Native'):
                    retest.loop_config(cell, runtime)
            else:
                cfg = retest.loop_config(cell, runtime)
                self.assertEqual((cfg.window, cfg.k, cfg.strategy, cfg.cache_strategy, cfg.decode_mode),
                                 ((15, 18), cell['k'], 'damped_euler', 'first', 'full'))
                self.assertEqual(cell['h'], 1 / cfg.k)
                self.assertIs(cfg.residual_transform, runtime)
        selected = [{'source_index': 447, 'group_id': 'LoopK3'},
                    {'source_index': 1, 'group_id': 'F3'}]
        work = retest.assignments(rows, manifest, 2, pairs=selected)
        self.assertEqual([(r['source_index'], g) for r, g in work],
                         [(447, 'LoopK3'), (1, 'F3')])

    def test_exact_prompt_native_chat_and_original_choice_order(self):
        row = synthetic_row()
        before = copy.deepcopy(row)
        tokenizer = FakeTokenizer()
        prepared = retest.prepare_row(row, tokenizer)
        expected = ("What is the correct answer to this question:Synthetic question {with braces}?\n"
                    "Choices:\n(A) option C\n(B) option A\n(C) option D\n(D) option B\n"
                    "Let's think step by step, then end your response with exactly one line in the form "
                    "Final answer: (X), where X is the letter of the correct option.")
        self.assertEqual(prepared['user_message'], expected)
        self.assertFalse(prepared['user_message'].endswith('\n'))
        self.assertEqual(prepared['displayed_choice_indices'], [0, 1, 2, 3])
        self.assertNotIn('option_source_indices', prepared)
        self.assertEqual(row, before)
        self.assertEqual(tokenizer.calls, [([{'role': 'user', 'content': expected}], False, True),
                                           ([{'role': 'user', 'content': expected}], True, True)])
        self.assertEqual(prepared['input_ids'], tokenizer.encode(prepared['prompt'], add_special_tokens=False))

    def test_gold_free_pool_reuses_text_without_legacy_token_projection(self):
        rows = [synthetic_row(i) for i in range(448)]
        pool = dict(target_gold_loaded=False, engineering_synthetic=False,
                    dataset_revision='56686c06f5e19865c153de0fdb11be3890014df7', rows=rows)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'synthetic-pool.json'
            path.write_text(json.dumps(pool))
            loaded = retest.load_rows(path)
        self.assertEqual(len(loaded), 448)
        for actual, original in zip(loaded, rows):
            self.assertEqual(actual['choices'], original['choices'])
            self.assertEqual(actual['question'], original['question'])
            self.assertNotIn('input_ids', actual)
            self.assertNotIn('prompt', actual)

    def test_generation_overrides_are_greedy_and_leave_model_default_untouched(self):
        model = SimpleNamespace(generation_config=dict(do_sample=True, num_beams=4,
                                temperature=.7, top_p=.8, top_k=20))
        config = retest.generation_config(model)
        self.assertEqual(model.generation_config['do_sample'], True)
        self.assertEqual((config['do_sample'], config['num_beams'], config['max_new_tokens']),
                         (False, 1, 8192))
        self.assertEqual((config['repetition_penalty'], config['pad_token_id'], config['eos_token_id']),
                         (1., 151643, [151645, 151643]))
        self.assertEqual([config[k] for k in ('temperature', 'top_p', 'top_k')], [None, None, None])


class GroupedOutputTests(unittest.TestCase):
    def test_partial_then_fresh_attempt_closure_keeps_truncated_and_first_valid(self):
        rows = [synthetic_row(i) for i in range(448)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = retest.persist_record(root, 'attempt1', 'worker0', raw_record(rows[0]))
            self.assertEqual(first.relative_to(root).as_posix(),
                             'groups/Native/attempts/attempt1/workers/worker0/records/000.jsonl')
            original_bytes = first.read_bytes()
            with self.assertRaises(FileExistsError):
                retest.persist_record(root, 'attempt1', 'worker0', raw_record(rows[0]))
            truncated = retest.persist_record(root, 'attempt1', 'worker1', raw_record(rows[1], truncated=True))
            # A real interrupted-write mechanism: the record exists but is incomplete JSON.
            bad = root / 'groups/Native/attempts/attempt1/workers/worker2/records/002.jsonl'
            bad.parent.mkdir(parents=True)
            bad.write_text('{"source_index": 2,')
            partial = retest.seal_group(root, 'Native', rows, ['attempt1'])
            self.assertEqual((partial['valid'], partial['truncated'], len(partial['invalid'])), (2, 1, 1))
            self.assertEqual(partial['missing'], list(range(2, 448)))
            self.assertFalse((root / 'groups/Native/group_complete.json').exists())
            # Duplicate attempt entries must never choose by the generated answer.
            duplicate = raw_record(rows[0])
            duplicate['raw_completion'] = 'different synthetic text in later attempt'
            retest.persist_record(root, 'attempt2', 'worker0', duplicate)
            for row in rows[2:]:
                retest.persist_record(root, 'attempt2', 'worker1', raw_record(row))
            completed = retest.seal_group(root, 'Native', rows, ['attempt1', 'attempt2'])
            self.assertEqual((completed['valid'], completed['missing'], completed['truncated']), (448, [], 1))
            self.assertEqual(len(completed['ignored_duplicate_paths']), 1)
            self.assertEqual(completed['extraction_status'], 'DEFERRED_TO_SCORING_GATE')
            index = [json.loads(line) for line in (root / 'groups/Native/index.jsonl').read_text().splitlines()]
            self.assertEqual(index[0]['path'], str(first))
            self.assertEqual(index[1]['path'], str(truncated))
            self.assertEqual(first.read_bytes(), original_bytes)
            self.assertEqual(json.loads((root / 'groups/Native/group_complete.json').read_text())['valid'], 448)
            other = retest.persist_record(root, 'attempt1', 'worker0', raw_record(rows[0], 'LoopK2'))
            self.assertNotEqual(other, first)
            self.assertTrue(other.is_file())

    def test_bounded_visibility_readback(self):
        with patch.object(Path, 'read_text', side_effect=[FileNotFoundError(), '{"closed": true}']) as read, \
             patch.object(retest.time, 'sleep') as sleep:
            self.assertEqual(retest.readback('not-actually-opened'), {'closed': True})
            self.assertEqual(read.call_count, 2)
            sleep.assert_called_once_with(.25)
        with patch.object(Path, 'read_text', side_effect=FileNotFoundError()) as read, \
             patch.object(retest.time, 'sleep'):
            with self.assertRaises(FileNotFoundError):
                retest.readback('not-actually-opened')
            self.assertEqual(read.call_count, 4)


@unittest.skipIf(torch is None, 'torch unavailable; use the existing CPU torch environment')
class RuntimeTensorTests(unittest.TestCase):
    def test_legacy_k2_k3_timing_single_row_decode_reuse_and_cleanup(self):
        for cell in retest.cells(contract()).values():
            if cell['policy'] not in ('fixed_t0', 'current_t'):
                continue
            runtime = retest.make_runtime(cell)
            base = torch.tensor([[[10., 2., 1.], [1., 9., 2.], [2., 3., 8.]]], dtype=torch.bfloat16)
            with runtime.question('synthetic', 2, (0, 1, 2), token_ids=(10, 11, 12)):
                with runtime.forward_context('prefill', 3):
                    for t in range(cell['k']):
                        delta = base * (t + 1)
                        result = runtime(delta, t)
                        self.assertEqual(result.dtype, torch.bfloat16)
                        self.assertTrue(torch.equal(result[:, :2], delta[:, :2]))
                        if cell['policy'] == 'fixed_t0' and t == 0:
                            self.assertIs(result, delta)
                        else:
                            self.assertFalse(torch.equal(result[:, 2], delta[:, 2]))
                expected_fit = list(range(cell['k'])) if cell['policy'] == 'current_t' else [0]
                self.assertEqual(sorted(runtime.directions), expected_fit)
                with patch('tflt.loopscope.phase11_runtime._fit_direction', side_effect=AssertionError('decode refit')):
                    with runtime.forward_context('decode', 1):
                        for t in range(cell['k']):
                            runtime(base[:, -1:], t)
            self.assertEqual(runtime.directions, {})
            self.assertEqual(runtime.cache_reset_count, 1)
            self.assertEqual(validate_calls(runtime), 2)
            prefills = [c for c in runtime.calls if c['forward_kind'] == 'prefill']
            self.assertEqual([c['direction_fit_t'] for c in prefills],
                             list(range(cell['k'])) if cell['policy'] == 'current_t' else [0] + [None]*(cell['k']-1))
            self.assertTrue(all(c['direction_fit_t'] is None for c in runtime.calls if c['forward_kind'] == 'decode'))

    def test_new_three_groups_keep_bf16_single_row_and_release_prefill_bank(self):
        configured = retest.cells(contract())
        for name in ('A', 'B', 'B-MN'):
            runtime = retest.make_runtime(configured[name])
            delta = torch.tensor([[[10., 2., 1.], [1., 9., 2.], [2., 3., 8.]]], dtype=torch.bfloat16)
            with runtime.question('synthetic', 2, (0, 1, 2), token_ids=(10, 11, 12)):
                with runtime.forward_context('prefill', 3):
                    for t in range(2):
                        result = runtime(delta, t)
                        self.assertEqual(result.dtype, torch.bfloat16)
                        self.assertTrue(torch.equal(result[:, :2], delta[:, :2]))
                with patch('tflt.loopscope.phase13_runtime.fit_spectrum', side_effect=AssertionError('decode refit')):
                    with runtime.forward_context('decode', 1):
                        for t in range(2):
                            runtime(delta[:, -1:], t)
            summary = runtime.summary()
            self.assertEqual(summary['fit_count'], 2)
            self.assertEqual(summary['decode_refits'], 0)
            self.assertTrue(summary['bank_released'])


if __name__ == '__main__':
    unittest.main()
