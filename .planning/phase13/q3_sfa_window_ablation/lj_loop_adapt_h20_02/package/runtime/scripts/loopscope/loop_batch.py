"""Fixed-seed batched ordinary Loop, with the historical one-row path as the oracle."""
from functools import wraps
from row_sampling import FixedSeedRowDraw

from phase12_worker import LayerCalls
from tflt.loopscope.phase11_accuracy import termination
from tflt.loopscope.phase11_adapter import _cache_length, _output_cache
from tflt.loopscope.phase13_gpqa_retest import (
    acquire, EOS_IDS, MAX_LENGTH, generation_config, loop_config, require,
)
from tflt.wrapper import looped_model


def generate(torch, model, tokenizer, rows, spec, limit, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cell, window = spec["config"], spec["window"]
    require(cell["policy"] == "loop" and cell["k"] in (2,3), "unexpected policy")
    for row in rows:
        ids = row["input_ids"]
        require(tokenizer.encode(row["prompt"], add_special_tokens=False)==ids, "tokenizer mismatch")
        require(len(ids)+8192 <= MAX_LENGTH, "context overflow")
    if len(rows) == 1:
        return [acquire(torch, model, tokenizer, rows[0], cell, LayerCalls, limit, window)]
    prompts = [row["input_ids"] for row in rows]
    width = max(map(len,prompts))
    ids = torch.tensor([[151643]*(width-len(p))+p for p in prompts], device=model.device)
    mask = torch.tensor([[0]*(width-len(p))+[1]*len(p) for p in prompts], device=model.device)
    config = generation_config(model,limit)
    expected_cache = 0
    forwards = 0
    calls = LayerCalls(model, window)
    try:
        with looped_model(model,loop_config(cell,None,window)):
            original = model.forward
            local = "forward" in model.__dict__
            @wraps(original)
            def measured(*args, **kwargs):
                nonlocal expected_cache, forwards
                stage = kwargs["input_ids"]
                length = stage.shape[1]
                before = _cache_length(kwargs.get("past_key_values"))
                require(before==expected_cache and length==(width if forwards==0 else 1)
                        and stage.shape[0]==len(rows), "uncached or mis-sized batch forward")
                if not forwards:
                    require(torch.equal(stage,ids) and torch.equal(kwargs["attention_mask"],mask),
                            "batch prefill differs")
                out = original(*args,**kwargs)
                expected_cache = _cache_length(_output_cache(out))
                require(expected_cache==before+length,"batch cache failed to advance")
                forwards+=1
                return out
            model.forward=measured
            try:
                sequences=model.generate(input_ids=ids,attention_mask=mask,generation_config=config,
                    use_model_defaults=False,logits_processor=[FixedSeedRowDraw(len(rows),ids.device,seed)])
            finally:
                if local:
                    model.forward=original
                else:
                    del model.forward
        proof=calls.validate(dict(arm="Loop",k=cell["k"]),dict(prefill_count=1,decode_count=forwards-1))
        require(torch.equal(sequences[:,:width],ids),"generated prefix differs")
        output=[]
        for seq in sequences[:,width:].tolist():
            eos=next((j+1 for j,t in enumerate(seq) if t in EOS_IDS),len(seq))
            require(all(t==151643 for t in seq[eos:]),"unexpected tokens after EOS")
            tokens=seq[:eos]
            row_proof=dict(proof,residual_transform=None,spectral_runtime_created=False,
                           direction_fitting_enabled=False,prefill_count=1,decode_count=len(tokens)-1,
                           last_cache_length=width+len(tokens)-1,cache_growth_closed=True,
                           batch_size=len(rows),physical_forward_count=forwards,
                           original_layer_calls_scope="physical padded batch")
            output.append(dict(raw_completion=tokenizer.decode(tokens,skip_special_tokens=True),
                  generated_text_with_special_tokens=tokenizer.decode(tokens,skip_special_tokens=False),
                  generated_token_ids=tokens,effective_generation_config=config.to_dict(),
                  runtime_evidence=row_proof,diagnostics=dict(status="NO_RESIDUAL_CALLBACK"),
                  extraction_status="DEFERRED_TO_SCORING_GATE",**termination(tokens,EOS_IDS,limit)))
        return output
    finally:
        calls.close()
