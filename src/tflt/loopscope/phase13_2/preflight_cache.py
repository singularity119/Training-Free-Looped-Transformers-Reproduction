"""Bounded cache-first checks against the observed first native traversal.

The oracle captures tensors directly before the adapter's rollback hook. It
does not use WindowCacheSnapshot or replay the adapter's transaction primitive.
Only scalar evidence leaves this function; cached tensors stay in memory.
"""
from .adapter import CACHE_FIELDS, HybridWindowAdapter, resolve_text_modules
from .probe import _reset_native_state


def _difference(actual, expected, *, atol, rtol):
    import torch

    expected = expected.to(device=actual.device, dtype=actual.dtype)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    return float((actual.float() - expected.float()).abs().max().item())


def _steps(model, input_ids, attention_mask, decode_ids):
    """A fresh unpadded prefill and the same teacher-forced token sequence."""
    import torch

    _reset_native_state(model)
    cache = None
    mask = attention_mask
    for index in range(len(decode_ids) + 1):
        if index == 0:
            ids = input_ids
        else:
            ids = input_ids.new_tensor([[decode_ids[index - 1]]])
            mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
        output = model(input_ids=ids, attention_mask=mask, past_key_values=cache,
                       use_cache=True, logits_to_keep=1)
        cache = output.past_key_values
        yield index, output


def run_cache_checks(model, input_ids, attention_mask, decode_ids, *,
                     atol=0.02, rtol=0.02):
    """Check starts 10..13, K1/step1 and K2/step0.5 on each cached step.

    ``decode_ids`` is a bounded, teacher-forced sequence of at least two tokens.
    This is an engineering check, not generation, scoring or an outcome panel.
    The caller freezes tolerances before running and owns the GPU permission.
    """
    import torch

    if model.training or input_ids.shape[0] != 1 or not bool(attention_mask.bool().all()):
        raise ValueError("cache preflight requires eval mode and one unpadded example")
    decode_ids = [int(token) for token in decode_ids]
    if len(decode_ids) < 2:
        raise ValueError("cache preflight requires at least two continuous decode steps")
    _, layers, _, _ = resolve_text_modules(model)
    if len(layers) < 17:
        raise ValueError("four phase checks at starts 10..13 require at least 17 layers")
    prompt_tokens = int(input_ids.shape[1])
    with torch.no_grad():
        native_logits = [output.logits.detach().cpu().clone()
                         for _, output in _steps(model, input_ids, attention_mask, decode_ids)]
        checks = []
        for start in range(10, 14):
            for k, step in ((1, 1.0), (2, 0.5)):
                adapter = HybridWindowAdapter(model, start, k=k, step=step)
                calls = [0] * len(layers)
                first_pass = {}
                handles = []

                def capture_first(module, args, kwargs, output):
                    if adapter.replaying:
                        return
                    if first_pass:
                        raise RuntimeError("multiple first traversals in one forward")
                    cache = kwargs["past_key_values"]
                    first_pass["state"] = {
                        field: {index: None if getattr(cache, field)[index] is None
                                else getattr(cache, field)[index].detach().clone()
                                for index in range(start, start + 4)}
                        for field in CACHE_FIELDS
                    }
                    first_pass["seq_length"] = int(cache.get_seq_length())
                    first_pass["window_full_lengths"] = {
                        index: int(cache.get_seq_length(index))
                        for index in range(start, start + 4)
                        if cache.layer_types[index] == "full_attention"
                    }
                    # This global flag is derived from the LAST linear layer.
                    # During prefill, downstream layers may not have run yet;
                    # initialization of each window slot is checked separately.
                    first_pass["global_previous_state_at_window"] = bool(cache.has_previous_state)

                try:
                    for index, layer in enumerate(layers):
                        def count(module, args, index=index):
                            calls[index] += 1
                        handles.append(layer.register_forward_pre_hook(count))
                    # Registration before adapter.__enter__ is essential: observe
                    # the first physical traversal before it restores its cache.
                    handles.append(layers[start + 3].register_forward_hook(
                        capture_first, with_kwargs=True))
                    records = []
                    with adapter:
                        for index, output in _steps(model, input_ids, attention_mask, decode_ids):
                            expected_calls = [k + 1 if start <= layer < start + 4 else 1
                                              for layer in range(len(layers))]
                            if calls != expected_calls:
                                raise AssertionError(f"physical layer calls {calls} != {expected_calls}")
                            if not first_pass:
                                raise AssertionError("first-pass cache oracle was not captured")
                            cache = output.past_key_values
                            expected_length = prompt_tokens + index
                            if (int(cache.get_seq_length()) != expected_length
                                    or first_pass["seq_length"] != expected_length):
                                raise AssertionError("cache length did not advance exactly once")
                            if not bool(cache.has_previous_state):
                                raise AssertionError("completed forward has uninitialized linear cache")
                            if index and not first_pass["global_previous_state_at_window"]:
                                raise AssertionError("continuous decode lost previous-state flag")
                            for layer, length in first_pass["window_full_lengths"].items():
                                if length != expected_length or int(cache.get_seq_length(layer)) != length:
                                    raise AssertionError("window KV length differs from first traversal")
                            maxima = {}
                            initialized = {}
                            for field, values in first_pass["state"].items():
                                maximum = 0.0
                                initialized[field] = []
                                for layer, expected in values.items():
                                    actual = getattr(cache, field)[layer]
                                    if (actual is None) != (expected is None):
                                        raise AssertionError(f"{field}/{layer} initialization differs")
                                    initialized[field].append(actual is not None)
                                    if actual is not None:
                                        maximum = max(maximum, _difference(actual, expected,
                                                                          atol=atol, rtol=rtol))
                                maxima[field] = maximum
                            if not bool(torch.isfinite(output.logits).all()):
                                raise AssertionError("nonfinite loop logits")
                            record = {"step": index, "kind": "prefill" if index == 0 else "decode",
                                      "cache_length": expected_length,
                                      "has_previous_state": bool(cache.has_previous_state),
                                      "oracle_previous_state_at_window": first_pass["global_previous_state_at_window"],
                                      "window_initialized": initialized,
                                      "first_pass_cache_max_abs_error": maxima,
                                      "physical_layer_calls": list(calls)}
                            if k == 1:
                                expected = native_logits[index].to(output.logits.device)
                                record["native_logits_max_abs_error"] = _difference(
                                    output.logits, expected, atol=atol, rtol=rtol)
                                agrees = bool(torch.equal(output.logits.argmax(-1), expected.argmax(-1)))
                                record["native_argmax_agreement"] = agrees
                                if not agrees:
                                    raise AssertionError("K1 native argmax differs")
                            records.append(record)
                            first_pass.clear()
                            calls[:] = [0] * len(layers)
                    checks.append({"start": start, "end_exclusive": start + 4,
                                   "k": k, "step_size": step, "steps": records})
                finally:
                    for handle in handles:
                        handle.remove()
        _reset_native_state(model)
    return {"atol": atol, "rtol": rtol, "prompt_tokens": prompt_tokens,
            "teacher_forced_decode_ids": decode_ids, "checks": checks,
            "oracle": "observed first physical traversal before rollback; direct tensor clones",
            "scope": "bounded synthetic cache transaction verification; no formal resource sizing"}
