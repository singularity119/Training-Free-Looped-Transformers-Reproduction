"""Bounded real-weight Gate B validation on one A100 per Gemma checkpoint."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch
import transformers
from tflt.loopscope.gemma4_extension.profile import resolve_text_modules
from tflt.loopscope.gemma4_extension.adapter import GemmaWindowAdapter
from tflt.loopscope.gemma4_extension.probe import (
    RawBoundaryProbe, generate_native_with_p0, replay_answer_probe, locate_answer,
)


def write(directory, name, data):
    with (directory / (name + ".json")).open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def close(actual, expected):
    torch.testing.assert_close(actual.float(), expected.float(), atol=.02, rtol=.02)
    return (actual.float() - expected.float()).abs().max().item()


@torch.inference_mode()
def run(args):
    out = args.attempt_dir
    binding = json.loads(args.representatives.read_text())
    assert args.checkpoint.name == binding["model_name"]
    assert transformers.__version__ == "5.11.0" and torch.__version__.split("+")[0] == "2.10.0"
    started = time.monotonic()
    print("CUDA initialization starting", time.time(), flush=True)
    torch.cuda.init()
    torch.cuda.synchronize()
    print("CUDA initialization seconds", time.monotonic()-started, flush=True)
    assert torch.cuda.device_count() == 1
    write(out, "environment", dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
          cuda=torch.version.cuda, transformers=transformers.__version__, binding=binding))
    tok = transformers.AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    cls = getattr(transformers, binding["loader_class"])
    model, info = cls.from_pretrained(args.checkpoint, local_files_only=True, dtype=torch.bfloat16,
                                      attn_implementation="eager", output_loading_info=True)
    write(out, "loading", {k:sorted(v) if isinstance(v,set) else v for k,v in info.items()})
    if any(info.values()):
        raise ValueError("inspect checkpoint loading diagnostics")
    print("moving model to CUDA", time.time(), flush=True)
    started = time.monotonic()
    model.cuda().eval()
    torch.cuda.synchronize()
    print("synchronized CUDA migration seconds", time.monotonic()-started, flush=True)
    print("CUDA transfer complete", time.time(), flush=True)
    decoder, layers, norm, head = resolve_text_modules(model)
    cfg = decoder.config
    assert cfg._attn_implementation == "eager" and cfg.final_logit_softcapping == 30
    probe = RawBoundaryProbe(layers,norm,head,30)
    ids = tok.apply_chat_template([dict(role="user",content="What is 2+3? (A) 5 (B) 6. Give a short explanation, then end with a separate line: Final answer: (A) or Final answer: (B).")], tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False, return_tensors="pt").cuda()
    assert ids[0,-1].item()==binding["synthetic_prompt_final_token_id"]
    mask=torch.ones_like(ids)
    eos=binding["eos_token_id"]
    suppress=binding["suppress_tokens"]
    print("native generation starting", time.time(), flush=True)
    def before_first_forward(module, inputs):
        torch.cuda.synchronize()
        first_start.append(time.monotonic())
        print("first forward starting", time.time(), flush=True)
        pre_hook.remove()

    def after_first_forward(module, inputs, output):
        torch.cuda.synchronize()
        print("first forward seconds", time.monotonic()-first_start[0], flush=True)
        post_hook.remove()

    first_start = []
    pre_hook = model.register_forward_pre_hook(before_first_forward)
    post_hook = model.register_forward_hook(after_first_forward)
    oracle=model.generate(input_ids=ids,attention_mask=mask,do_sample=False,max_new_tokens=128,
                          eos_token_id=eos,pad_token_id=0,suppress_tokens=suppress or None,
                          return_dict_in_generate=True,output_logits=True,use_cache=True)
    errors=[]
    def observe(i, logits):
        errors.append(close(logits,oracle.logits[i]))
    print("native generation complete; manual generation starting", time.time(), flush=True)
    result=generate_native_with_p0(model,probe,ids,mask,max_new_tokens=128,eos_token_ids=eos,
                                   suppress_token_ids=suppress,step_observer=observe,atol=.02,rtol=.02)
    tokens=result["generated_ids"]
    assert tokens==oracle.sequences[0,ids.shape[1]:].tolist()
    anchor=locate_answer(tok,tokens,allowed_letters="AB",truncated=result["truncated"],terminal_token_ids=eos)
    print("answer replay starting", time.time(), flush=True)
    replay=replay_answer_probe(model,probe,ids,mask,tokens,anchor,atol=.02,rtol=.02)
    write(out,"generation",dict(ids=tokens,anchor=asdict(anchor),native_errors=errors,
          p0=result["p0"]["projection_max_abs"],boundaries=len(result["p0"]["entropy"]),
          panswer=None if replay is None else replay["projection_max_abs"],
          replay_error=None if replay is None else close(replay["native_logits"],oracle.logits[anchor.token_index].cpu())))
    del result,replay,oracle
    length=2048
    long_ids=ids.repeat(1,length//ids.shape[1]+1)[:,:length]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started=time.monotonic()
    attention_masks={}
    def capture_mask(layer, positional, kwargs):
        value=kwargs["attention_mask"]
        attention_masks[layer.self_attn.layer_idx]=dict(shape=list(value.shape),
            first_visible=bool(value[0,0,-1,0].item() if value.dtype==torch.bool else value[0,0,-1,0].item()==0))
    hooks=[layers[i].register_forward_pre_hook(capture_mask,with_kwargs=True) for i in (0,5)]
    base=model(input_ids=long_ids,use_cache=True,logits_to_keep=1)
    for hook in hooks: hook.remove()
    torch.cuda.synchronize()
    elapsed=time.monotonic()-started
    cache=base.past_key_values
    lengths=[int(layer.keys.shape[-2]) for layer in cache.layers]
    assert not attention_masks[0]["first_visible"] and attention_masks[5]["first_visible"]
    assert lengths[5]==length and lengths[0]==(511 if len(layers)==42 else length)
    started=time.monotonic()
    for _ in range(32):
        token=base.logits[:,-1].clone()
        if suppress: token[:,suppress]=-torch.inf
        base=model(input_ids=token.argmax(-1,keepdim=True),past_key_values=base.past_key_values,use_cache=True,logits_to_keep=1)
    torch.cuda.synchronize()
    write(out,"long_context",dict(prompt_tokens=length,decode_steps=32,prefill_seconds=elapsed,
          decode_seconds=time.monotonic()-started,physical_prefill_lengths=lengths,attention_masks=attention_masks,
          cache_layers=[type(l).__name__ for l in cache.layers],peak_allocated=torch.cuda.max_memory_allocated(),
          peak_reserved=torch.cuda.max_memory_reserved(),dispatch=cfg._attn_implementation))
    del base,cache
    start=22 if len(layers)==42 else 15
    sample=long_ids[:,:cfg.sliding_window+2]
    for k in (1,2):
        native_cache=loop_cache=None
        checks=[]
        for inputs in [sample,ids[:,:1],ids[:,1:2]]:
            ref=model(input_ids=inputs,past_key_values=native_cache,use_cache=True,logits_to_keep=1)
            native_cache=ref.past_key_values
            with GemmaWindowAdapter(model,start,k=k,step=1 if k==1 else .5) as adapter:
                actual=model(input_ids=inputs,past_key_values=loop_cache,use_cache=True,logits_to_keep=1)
            loop_cache=actual.past_key_values
            assert adapter.last_counts==dict(virtual_passes=k,stash_passes=1)
            assert native_cache.get_seq_length()==loop_cache.get_seq_length()
            differences=[close(getattr(loop_cache.layers[i],field),getattr(native_cache.layers[i],field))
                         for i in range(start,min(start+4,len(native_cache.layers))) for field in ("keys","values")]
            checks.append(dict(cache_error=max(differences),length=int(loop_cache.get_seq_length()),
                          logits_error=close(actual.logits,ref.logits) if k==1 else None))
        write(out,f"cache_k{k}",dict(start=start,checks=checks))
    if anchor.status!="ok": raise ValueError("semantic answer anchor missing")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("checkpoint","representatives","attempt-dir"):
        parser.add_argument("--"+key,type=Path,required=True)
    arguments=parser.parse_args()
    run(arguments)
