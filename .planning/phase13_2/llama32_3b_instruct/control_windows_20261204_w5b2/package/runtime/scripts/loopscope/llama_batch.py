"""Batch Llama generation with independent per-question SFA state and EOS."""
from contextlib import contextmanager, ExitStack
from functools import wraps

import torch

from sfa_runtime import make_runtime
from tflt.config import LoopConfig
from tflt.wrapper import looped_model
from tflt.loopscope.phase11_accuracy import termination
from tflt.loopscope.phase11_adapter import generation_token_metadata, _cache_length, _output_cache


class RowInterventions:
    def __init__(self, rows, cell):
        self.runtimes = [make_runtime(cell, r["benchmark"]) if "m" in cell else None for r in rows]
        self.active = [True] * len(rows)

    def __call__(self, delta, t):
        if delta.shape[0] != len(self.runtimes):
            raise ValueError("residual batch size differs")
        parts = []
        for i, runtime in enumerate(self.runtimes):
            part = delta[i:i+1]
            parts.append(runtime(part, t) if self.active[i] else part)
        return torch.cat(parts, dim=0)

    @contextmanager
    def lifecycle(self, model, inputs, masks, rows, special, pad, eos):
        original = model.forward
        expected_length = 0
        @wraps(original)
        def forward(*args, **kwargs):
            nonlocal expected_length
            ids = kwargs["input_ids"]
            length = ids.shape[1]
            before = _cache_length(kwargs.get("past_key_values"))
            if before != expected_length or kwargs.get("use_cache") is False:
                raise ValueError("discontinuous generation cache")
            if before == 0:
                if not torch.equal(ids, inputs) or not torch.equal(kwargs["attention_mask"], masks):
                    raise ValueError("prompt or left-padding mask changed")
                kind = "prefill"
            else:
                if length != 1:
                    raise ValueError("expected single-token cached decode")
                kind = "decode"
                for i, token in enumerate(ids[:, 0].tolist()):
                    if token in eos:
                        self.active[i] = False
            with ExitStack() as step:
                for i, runtime in enumerate(self.runtimes):
                    if self.active[i] and runtime is not None:
                        step.enter_context(runtime.forward_context(kind, length))
                out = original(*args, **kwargs)
            expected_length += length
            if _cache_length(_output_cache(out)) != expected_length:
                raise ValueError("cache did not grow by the input width")
            return out
        with ExitStack() as questions:
            for i, runtime in enumerate(self.runtimes):
                if runtime is not None:
                    m = generation_token_metadata(inputs[i].tolist(), masks[i].tolist(), special, pad)
                    questions.enter_context(runtime.question(rows[i]["identity"], m["position"],
                                                            m["valid_positions"], m["token_ids"]))
            model.forward = forward
            try:
                yield
            finally:
                model.forward = original


def generate_batch(model, tokenizer, rows, cell, window, limit=8192):
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": r["user_message"]}],
               tokenize=True, add_generation_prompt=True, date_string="26 Nov 2026") for r in rows]
    width = max(map(len, prompts))
    if width + limit > model.config.max_position_embeddings:
        raise ValueError("input exceeds model context")
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos[0]
    inputs = torch.full((len(rows), width), pad, dtype=torch.long, device=model.device)
    masks = torch.zeros_like(inputs)
    for i, prompt in enumerate(prompts):
        inputs[i, -len(prompt):] = torch.tensor(prompt, device=model.device)
        masks[i, -len(prompt):] = 1
    intervention = RowInterventions(rows, cell)
    cfg = LoopConfig(model_alias="llama32_3b", window=(window[0], window[1]-1), k=cell["k"],
                     strategy="damped_euler", cache_strategy="first", decode_mode="full",
                     residual_transform=intervention if "m" in cell else None)
    with torch.inference_mode(), looped_model(model, cfg), intervention.lifecycle(
            model, inputs, masks, rows, tokenizer.all_special_ids, pad, eos):
        result = model.generate(input_ids=inputs, attention_mask=masks, max_new_tokens=limit,
                    use_cache=True, do_sample=False, num_beams=1, temperature=None, top_p=None,
                    top_k=None, pad_token_id=pad)
    if not torch.equal(result[:, :width], inputs):
        raise ValueError("prompt prefix changed")
    records = []
    for i, tokens in enumerate(result[:, width:].tolist()):
        end = next((j + 1 for j, token in enumerate(tokens) if token in eos), len(tokens))
        if any(token != pad for token in tokens[end:]):
            raise ValueError("unexpected tokens after EOS")
        tokens = tokens[:end]
        runtime = intervention.runtimes[i]
        diag = runtime.compact_summary() if runtime is not None else {}
        if runtime is not None:
            # The saved input_ids omit left padding, so use their coordinate system.
            diag["prefill_position"] -= width - len(prompts[i])
        if runtime and (diag["fit_count"] != (1 if cell["policy"]=="fixed_t0" else 2)
                        or diag["decode_refits"] or not diag["bank_released"]):
            raise ValueError("unexpected per-question SFA lifecycle")
        records.append(dict(input_ids=prompts[i], generated_ids=tokens,
                       generated_text=tokenizer.decode(tokens, skip_special_tokens=True),
                       raw_generated_text=tokenizer.decode(tokens, skip_special_tokens=False),
                       diagnostics=diag, **termination(tokens, eos, limit)))
    return records
