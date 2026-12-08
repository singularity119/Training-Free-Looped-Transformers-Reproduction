#!/usr/bin/env python3
"""Deferred model download; NOT executed during preparation. Fresh destination only."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
REVISION = 'cdbee75f17c01a7cc42f958dc650907174af0554'
ASSETS = ['config.json', 'generation_config.json', 'tokenizer_config.json',
          'tokenizer.json', 'vocab.json', 'merges.txt', 'model.safetensors.index.json',
          'model-00001-of-00003.safetensors', 'model-00002-of-00003.safetensors',
          'model-00003-of-00003.safetensors']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    from huggingface_hub import HfApi, snapshot_download
    info = HfApi().model_info(MODEL, revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        raise ValueError('resolved model revision differs')
    expected_sizes = {entry.rfilename: entry.size for entry in info.siblings if entry.rfilename in ASSETS}
    snapshot_download(repo_id=MODEL, revision=REVISION, local_dir=str(destination), allow_patterns=ASSETS)
    files = sorted(path.name for path in destination.iterdir() if path.is_file())
    if files != sorted(ASSETS):
        raise ValueError('downloaded model/tokenizer asset inventory differs')
    for name in files:
        if not expected_sizes.get(name) or (destination / name).stat().st_size != expected_sizes[name]:
            raise ValueError('downloaded asset size differs: ' + name)
    index = json.loads((destination / 'model.safetensors.index.json').read_text())
    if set(index['weight_map'].values()) != {name for name in ASSETS if name.endswith('.safetensors')}:
        raise ValueError('weight index does not close downloaded shards')
    config = json.loads((destination / 'config.json').read_text())
    if (config['model_type'], config['num_hidden_layers'], config['hidden_size'], config['torch_dtype']) != ('qwen3',36,2560,'bfloat16'):
        raise ValueError('model config differs from frozen target')
    receipt = {'model':MODEL, 'revision':REVISION, 'tokenizer_revision':REVISION,
               'acquisition_method':'huggingface_snapshot_download',
               'source_url':f'https://huggingface.co/{MODEL}/tree/{REVISION}',
               'complete':True, 'files':files, 'sizes':expected_sizes,
               'completed_utc':datetime.now(timezone.utc).isoformat(),
               'destination':str(destination)}
    with (destination / 'provenance.json').open('x') as stream:
        json.dump(receipt, stream, indent=2)
    print(json.dumps({'complete':True, 'destination':str(destination), 'files':len(files)}))


if __name__ == '__main__':
    main()
