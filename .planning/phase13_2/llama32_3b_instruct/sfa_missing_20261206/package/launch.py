"""Replay only the specified missing window/config/question tuples on one A100."""
import json
from pathlib import Path
import shutil
import sys
import tempfile

import torch
import transformers

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'runtime/scripts/loopscope'), str(ROOT/'runtime/src')]
from llama_worker import generate, valid

def run():
    gpu = torch.cuda.get_device_name(0)
    assert torch.cuda.device_count() == 1 and 'A100' in gpu
    base = Path('/jindofs_temp/users/557030/tflt')
    historical = '/jindofs_temp/users/557030/tflt/frozen_ckpts/meta-llama/Llama-3.2-3B-Instruct'
    model_path = base / 'frozen_ckpts/meta-llama/Llama-3.2-3B-Instruct'
    output = base / 'll32sfa12fill01/output'
    targets = json.loads((ROOT/'items.json').read_bytes())
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16,
        attn_implementation='eager', local_files_only=True).to('cuda').eval()
    assert model.config.model_type == 'llama' and len(model.model.layers) == 28
    for t in targets:
        row, cell, window = t['row'], t['config'], t['window']
        folder = output / f'w{window[0]}_{window[1]}' / cell['group_id']
        folder.mkdir(parents=True, exist_ok=True)
        dst = folder / f"{t['index']:04d}.json"
        key = dict(identity=row['identity'], benchmark=row['benchmark'], task=row['task'],
                   stratum=row['stratum'], config=cell, config_name=cell['group_id'],
                   window=window, pair_index=t['pair_index'], model_dir=historical, target_gold_loaded=False)
        if dst.exists():
            valid(json.loads(dst.read_bytes()), key)
            continue
        torch.manual_seed(20261104)
        record = dict(**key, **generate(model, tokenizer, row, cell, window=window),
                      device=gpu, torch_version=torch.__version__, transformers_version=transformers.__version__)
        valid(record, key)
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp)/dst.name
            local.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False))
            shutil.copyfile(local, dst)
        valid(json.loads(dst.read_bytes()), key)
    (output/'_SUCCESS.json').write_text(json.dumps(dict(rows=len(targets), device=gpu)))

if __name__ == '__main__':
    run()
