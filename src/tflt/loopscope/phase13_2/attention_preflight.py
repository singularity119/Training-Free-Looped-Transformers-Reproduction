"""SDPA dispatch evidence without selecting or forcing a PyTorch kernel."""
from contextlib import contextmanager


@contextmanager
def trace_sdpa():
    import torch.nn.functional as functional
    original = functional.scaled_dot_product_attention
    trace = {"calls": 0, "prefill_calls": 0, "decode_calls": 0, "examples": {}}

    def counted(query, key, value, *args, **kwargs):
        phase = "decode" if query.shape[-2] == 1 else "prefill"
        trace["calls"] += 1
        trace[phase + "_calls"] += 1
        if phase not in trace["examples"]:
            mask = kwargs.get("attn_mask", args[0] if args else None)
            trace["examples"][phase] = {
                "query_shape": list(query.shape), "key_shape": list(key.shape),
                "mask_shape": None if mask is None else list(mask.shape),
                "mask_dtype": None if mask is None else str(mask.dtype),
                "is_causal": kwargs.get("is_causal", False),
                "enable_gqa": kwargs.get("enable_gqa", False), "dtype": str(query.dtype)}
        return original(query, key, value, *args, **kwargs)

    functional.scaled_dot_product_attention = counted
    try:
        yield trace
    finally:
        functional.scaled_dot_product_attention = original


def verify_sdpa(model, tokenizer, probe):
    """Small native-generate oracle, plus two profiled real forwards.

    Only the currently selected SDPA route is checked. No equality to eager is
    required, and a missing synthetic semantic answer remains missing.
    """
    import torch
    from .probe import _reset_native_state
    from .preflight_generation import verify_generation
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Compute 2 + 3. Explain in one short sentence. "
          "End on a new line with Final answer: (A) if it is 5, otherwise Final answer: (B)."}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_dict=False, return_tensors="pt").to("cuda")
    mask = torch.ones_like(ids)
    oracle = verify_generation(model, tokenizer, probe, ids, mask,
        max_new_tokens=128, eos_id=248046, pad_id=248044,
        allowed_letters="AB", atol=0.02, rtol=0.02)
    _reset_native_state(model)
    with torch.no_grad(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        output = model(input_ids=ids, attention_mask=mask, use_cache=True, logits_to_keep=1)
        next_id = output.logits[:, -1].argmax(dim=-1).reshape(1, 1)
        output = model(input_ids=next_id,
            attention_mask=torch.cat((mask, mask.new_ones((1, 1))), dim=1),
            past_key_values=output.past_key_values, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize()
    operators = sorted({item.key for item in profile.key_averages()
                        if "scaled_dot_product" in item.key})
    if not any("_scaled_dot_product_" in name for name in operators):
        raise RuntimeError("no concrete PyTorch SDPA operator observed")
    del output
    _reset_native_state(model)
    return {"native_generation": oracle, "actual_sdpa_operators": operators,
            "forced_kernel": None, "output_attentions": False,
            "cross_backend_equivalence_required": False,
            "semantic_anchor_missing_is_not_substituted": True}
