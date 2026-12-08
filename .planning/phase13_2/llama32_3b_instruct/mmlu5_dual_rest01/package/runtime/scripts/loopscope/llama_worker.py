"""Batch-one Llama MMLU 5-shot continuation likelihood under frozen Loop/SFA."""
import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tflt.config import LoopConfig
from tflt.wrapper import looped_model
from tflt.loopscope.phase11_adapter import generation_forward_context
from sfa_runtime import make_runtime

LETTERS = 'ABCD'


class Audit:
    def __init__(self):
        self.counts = Counter()

    def record(self, event, payload):
        self.counts[event] += 1


def encode(tok, row):
    prompt = row['prompt']
    ids = tok.encode(prompt, add_special_tokens=False)
    choices = []
    for letter in LETTERS:
        full = tok.encode(prompt+' '+letter, add_special_tokens=False)
        if full[:-1] != ids or [full[-1]] != tok.encode(' '+letter, add_special_tokens=False):
            raise ValueError('candidate is not a single continuation token at the prompt boundary')
        choices.append(full[-1])
    if len(set(choices)) != 4 or len(row['dev_indices']) != 5:
        raise ValueError('unexpected candidate or demonstration membership')
    return ids,choices


@torch.inference_mode()
def score(model, tok, row, encoded, window, cell):
    ids, choices = encoded
    audit = Audit()
    runtime = make_runtime(cell,'mmlu') if 'm' in cell else None
    wrapper = nullcontext() if cell['policy']=='native' else looped_model(model,
        LoopConfig(model_alias='llama32_3b',window=(window[0],window[1]-1),k=cell['k'],
                   strategy='damped_euler',cache_strategy='first',decode_mode='full',
                   residual_transform=runtime,audit_collector=audit))
    x = torch.tensor([ids],device=model.device)
    with wrapper, generation_forward_context(model,runtime,row['identity'],ids,
            special_ids=tok.all_special_ids,pad_token_id=tok.pad_token_id) as report:
        y=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=True,logits_to_keep=1)
        lp=y.logits[0,-1].float().log_softmax(-1)[choices]
    if not torch.isfinite(lp).all() or (report['prefill_count'],report['decode_count'])!=(1,0):
        raise ValueError('invalid candidate likelihood or model call count')
    expected=0 if cell['policy']=='native' else cell['k']
    if audit.counts['body_call']!=expected or audit.counts['stash_pass']!=int(expected>0):
        raise ValueError('unexpected window body or cache pass count')
    diagnostics=runtime.compact_summary() if runtime else None
    if diagnostics and (diagnostics['fit_count']!=(1 if cell['policy']=='fixed_t0' else 2)
                        or diagnostics['fit_error_count'] or not diagnostics['bank_released']):
        raise ValueError('unexpected SFA execution')
    return dict(identity=row['identity'],source_index=row['source_index'],subject=row['subject'],
        window=window,config=cell,dev_indices=row['dev_indices'],prompt_tokens=len(ids),
        candidate_ids=choices,logprob=lp.tolist(),prediction=LETTERS[int(lp.argmax())],
        loop_body_calls=expected,stash_passes=audit.counts['stash_pass'],spectral=diagnostics)


def read_file(path):
    while True:
        try:
            data=path.read_bytes()
            if data:return data
        except FileNotFoundError:
            pass
        time.sleep(2)


def run(root, rank, world):
    cfg=json.loads((root/'config.json').read_text())
    panel=list(map(json.loads,(root/'formal.jsonl').open()))
    assert len(panel)==cfg['target_count'] and world==8 and 0<=rank<world
    tokenizer=AutoTokenizer.from_pretrained(cfg['model_dir'],local_files_only=True)
    examples=[(r,encode(tokenizer,r)) for r in panel[rank::world]]
    model=AutoModelForCausalLM.from_pretrained(cfg['model_dir'],torch_dtype=torch.bfloat16,
        attn_implementation='eager',local_files_only=True).to('cuda').eval()
    assert model.config.model_type=='llama' and len(model.model.layers)==28
    for window in cfg['windows']:
        for cell in cfg['cells']:
            group=root/'output'/f'w{window[0]}_{window[1]}'/cell['group_id']
            group.mkdir(parents=True,exist_ok=True)
            results=[score(model,tokenizer,row,encoded,window,cell) for row,encoded in examples]
            payload=''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in results).encode()
            path=group/f'rank-{rank}.jsonl'
            path.write_bytes(payload)
            if read_file(path)!=payload:raise IOError(f'shard content differs: {path}')
            if rank==0:
                seen={}
                for k in range(world):
                    data=read_file(group/f'rank-{k}.jsonl')
                    records=[json.loads(line) for line in data.split(b'\n') if line]
                    assert [r['identity'] for r in records]==[r['identity'] for r in panel[k::world]]
                    assert all(r['window']==window and r['config']==cell for r in records)
                    seen[str(k)]=hashlib.sha256(data).hexdigest()
                (group/'_SUCCESS.json').write_text(json.dumps(dict(rows=len(panel),sha256=seen,window=window,config=cell)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--rank',type=int,required=True)
    parser.add_argument('--world',type=int,required=True)
    run(**vars(parser.parse_args()))
