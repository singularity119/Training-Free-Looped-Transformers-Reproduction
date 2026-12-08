from pathlib import Path
import sys,json
p=Path(__file__).resolve().parent
pkg=p/'package'
sys.path[:0]=[str(pkg/'runtime/src'),str(pkg/'runtime/scripts/loopscope')]
from llama_worker import encode,score
from transformers import AutoTokenizer,LlamaConfig,LlamaForCausalLM
import torch
torch.manual_seed(20261104)
torch.set_num_threads(1)
tok=AutoTokenizer.from_pretrained(p.with_name('mmlu5_dual01')/'data/tokenizer',local_files_only=True)
rows=list(map(json.loads,(pkg/'formal.jsonl').open()))
encoded=[encode(tok,r) for r in rows]
assert len({tuple(c) for _,c in encoded})==1
cfg=json.loads((pkg/'config.json').read_text())
# Use the real route on a small Llama decoder and a compact synthetic input.
m=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=20,num_attention_heads=4,num_key_value_heads=2,attn_implementation='eager')).eval()
ids=[1,4,9,11,18];cs=[3,6,8,14]
with torch.inference_mode():
 direct=m(input_ids=torch.tensor([ids]),use_cache=True).logits[0,-1].float().log_softmax(-1)[cs]
for window in cfg['windows']:
 for cell in cfg['cells']:
    r=score(m,tok,rows[0],(ids,cs),window,cell)
    if cell['policy']=='native': torch.testing.assert_close(torch.tensor(r['logprob']),direct)
    if cell['group_id']=='Loop_K3': assert r['loop_body_calls']==3 and r['stash_passes']==1
print(json.dumps(dict(prompts=len(rows),candidate_boundaries=4*len(rows),candidate_ids=encoded[0][1],
   token_lengths=[min(len(ids) for ids,_ in encoded),max(len(ids) for ids,_ in encoded)],routes=38,k3_body_per_window=3)))
