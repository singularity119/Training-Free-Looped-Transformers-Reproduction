"""CPU Llama smoke with the production worker and all frozen cells."""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parent/"package"
sys.path[:0]=[str(root/"runtime/src"),str(root/"runtime/scripts/loopscope")]
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from llama_worker import generate
torch.set_num_threads(1)
torch.manual_seed(1)
model=LlamaForCausalLM(LlamaConfig(vocab_size=48,hidden_size=24,intermediate_size=32,
    num_hidden_layers=20,num_attention_heads=4,num_key_value_heads=2,
    max_position_embeddings=128,eos_token_id=47,attn_implementation="eager")).eval()
class Tokenizer:
    all_special_ids=[0,47]
    pad_token_id=0
    def apply_chat_template(self,*args,**kwargs):return torch.tensor([[1,3,8,5]])
    def decode(self,ids,**kwargs):return str(ids)
outputs=[]
for cell in json.loads((root/"config.json").read_text())["cells"]:
    pred=generate(model,Tokenizer(),dict(identity="sample",benchmark="gpqa_main",user_message="input"),cell,3,window=(12,16))
    outputs.append(pred["generated_ids"])
assert len(outputs)==19 and outputs[0]==outputs[1]
print("19 Llama routes passed; Native/K1 tokens matched")
