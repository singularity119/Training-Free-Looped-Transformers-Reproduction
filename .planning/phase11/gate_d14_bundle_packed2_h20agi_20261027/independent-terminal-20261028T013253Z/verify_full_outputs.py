"""Read-only full D14 output verification; no gold/model weights/input persistence."""
import concurrent.futures
import csv
import datetime
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

REPO = Path('/Users/singularity/Desktop/tflt_digai/tflt')
OUT = Path(__file__).resolve().parent
sys.path[:0] = ['/tmp/d14-terminal-tokenizers-20261028', str(REPO / 'src'), str(REPO / 'scripts/loopscope')]
from tokenizers import Tokenizer
import analyze_phase11_d14 as analyzer
from analyze_phase11_d8 import flattened
from d14_contract import metadata
from tflt.loopscope.phase11_d14 import validate_job, validate_pool

ROOT = 'oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase11/d14/packed2-h20agi-20261027T083735Z/'
MOUNT = '/jindofs_temp/users/557030/tflt/phase11/d14/packed2-h20agi-20261027T083735Z/'
OLD_ROOT = 'oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase11/d14/normal8-q16-20261027T011935Z/'
OLD_MOUNT = '/jindofs_temp/users/557030/tflt/phase11/d14/normal8-q16-20261027T011935Z/'
MODEL = 'oss://sampool-bucket/deltalake/other_sample/users/270228/huggingface/Qwen/Qwen3-4B-Thinking-2507/'
TOOL = '/Users/singularity/.local/bin/ossutil'

def fetch(url):
    return subprocess.check_output([TOOL, 'cat', url, '-e', 'oss-cn-zhangjiakou.aliyuncs.com', '-q'], timeout=45)

def url_for(path):
    path = str(path)
    for mount, root in ((MOUNT, ROOT), (OLD_MOUNT, OLD_ROOT)):
        if path.startswith(mount):
            return root + path[len(mount):]
    raise ValueError('unapproved mount: ' + path)

class ExactTokenizer:
    def __init__(self):
        config = json.loads(fetch(MODEL + 'tokenizer_config.json'))
        assert config['clean_up_tokenization_spaces'] is False
        assert config['tokenizer_class'] == 'Qwen2Tokenizer'
        self.backend = Tokenizer.from_str(fetch(MODEL + 'tokenizer.json').decode())
    def decode(self, ids, skip_special_tokens=True):
        return self.backend.decode(ids, skip_special_tokens=skip_special_tokens)
    def encode(self, text, add_special_tokens=False):
        return self.backend.encode(text, add_special_tokens=add_special_tokens).ids
    def convert_tokens_to_ids(self, token):
        return self.backend.token_to_id(token)

def main():
    began = time.monotonic()
    closure = json.loads((OUT / 'launch/formal-attempt1/closure/closure.json').read_text())
    registry = closure['registry']
    tokenizer = ExactTokenizer()
    cache, requested = {}, set()
    for job in registry['jobs']:
        validate_job(job)
        requested.add(job['pool'])
        source = job.get('reuse_source_job', job)
        requested.add(str(Path(job['run_root']) / 'command_args.json'))
        if 'reuse_source_job' not in job:
            requested.add(str(Path(job['run_root']) / 'summary.json'))
        for index in job['indices']:
            requested.add(str(Path(job['run_root']) / 'complete' / f'{index:06d}.json'))
    def read_one(path):
        return path, json.loads(fetch(url_for(path)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for n, (path, value) in enumerate(pool.map(read_one, sorted(requested)), 1):
            cache[path] = value
            if n % 200 == 0:
                print(json.dumps({'fetched_objects': n, 'expected': len(requested)}), flush=True)
    for job in registry['jobs']:
        source = job.get('reuse_source_job', job)
        meta = metadata(source, validate_job(job), validate_pool(cache[job['pool']]))
        assert cache[str(Path(job['run_root']) / 'command_args.json')] == meta
    with patch.object(analyzer, 'read', side_effect=lambda path: cache[str(path)]):
        data, pool = analyzer.load_all(registry, tokenizer)
    predictions = [json.loads(line) for line in (OUT / 'launch/formal-attempt1/closure/predictions.jsonl').read_text().splitlines()]
    assert flattened(data) == predictions, 'independently decoded full output differs from saved pre-gold closure'
    pairs = [(job['cell_key'], i) for job in registry['jobs'] for i in job['indices']]
    assert len(pairs) == len(set(pairs)) == 1344
    reused = sum(len(job['indices']) for job in registry['jobs'] if 'reuse_source_job' in job)
    assert reused == 610
    gold_receipt = json.loads((OUT / 'launch/formal-attempt1/analysis/gold_read_receipt.json').read_text())
    assert datetime.datetime.fromisoformat(closure['timestamp_utc']) < datetime.datetime.fromisoformat(gold_receipt['timestamp_utc'])
    assert gold_receipt['prior_prediction_closed'] is True and gold_receipt['n'] == 448
    result = {'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'status': 'INDEPENDENT_FULL_OUTPUT_VALIDATED', 'records': 1344,
        'per_cell': {key: len(rows) for key, rows in data.items()}, 'unique_cell_index': len(set(pairs)),
        'source_commits': sorted({job['source_commit'] for job in registry['jobs']}),
        'old_records_reused': reused, 'new_records': 1344-reused,
        'checks': ['all raw record/telemetry original full-job bindings', 'canonical identity/options/seed',
            'all token counts and EOS/32768 lifecycle', 'exact tokenizer full-text decode',
            'whole-output S2 and diagnostic final-span extraction', 'all prefill/decode/cache/online-hook counters',
            'same gold-free canonical rows across old/new pools', 'new shard RAW_COMPLETE summaries',
            'old complete records individually valid without old shard summary',
            'independent compact predictions equal original pre-gold closure', '1344 unique entries and three448',
            'gold-read timestamp strictly follows full closure'],
        'tokenizer_implementation': 'tokenizers0.21.4 from exact OSS tokenizer.json; Qwen2 config cleanup=false',
        'model_weights_read': False, 'gold_read_locally': False,
        'raw_input_pool_persisted_locally': False, 'raw_output_persisted_locally': False,
        'elapsed_seconds': time.monotonic()-began,
        'max_generated_tokens': {k: max(r['generated_token_count'] for r in rows) for k, rows in data.items()}}
    (OUT / 'independent-full-output-verification.json').write_text(json.dumps(result, indent=2)+'\n')
    manifest = [{'cell': j['cell_key'], 'source_commit': j['source_commit'], 'reused': 'reuse_source_job' in j,
        'indices': j['indices'], 'run_root': j['run_root'], 'complete_objects': [url_for(str(Path(j['run_root']) / 'complete' / f'{i:06d}.json')) for i in j['indices']]} for j in registry['jobs']]
    (OUT / 'raw-output-oss-manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(result), flush=True)

if __name__ == '__main__':
    main()
