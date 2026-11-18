"""Native Gemma 4 full-vocabulary probes using the frozen 13-2 anchors.

Gemma cache and output projection are deliberately independent of the Qwen
runtime. Only gold-independent anchor parsing and attention positions are reused.
"""
from __future__ import annotations

from tflt.loopscope.phase13_2.probe import (
    AnswerAnchor, last_attention_valid, locate_answer,
)


class RawBoundaryProbe:
    """Capture native B0..BL and apply final norm, head, then logit softcap.

    The pinned Transformers 5.11.0 implementation keeps all residual rows and
    slices only the head input with logits_to_keep=1. Intermediate vocabulary
    projections are reduced one boundary at a time.
    """
    def __init__(self, layers, norm, head, final_logit_softcapping):
        self.layers = list(layers)
        self.norm, self.head = norm, head
        self.final_logit_softcapping = final_logit_softcapping
        if not self.layers:
            raise ValueError("text layer list must not be empty")

    def project(self, hidden):
        logits = self.head(self.norm(hidden))
        cap = self.final_logit_softcapping
        if cap is not None:
            logits = (logits / cap).tanh() * cap
        return logits

    def capture(self, forward, positions, *, atol=1e-5, rtol=1e-4):
        import torch
        boundaries, lengths, handles = [], [], []
        initial_length = None

        def select(hidden):
            selected_positions = positions.to(hidden.device)
            rows = torch.arange(hidden.shape[0], device=hidden.device)
            return hidden[rows, selected_positions].detach().clone()

        def entry(module, args, kwargs):
            nonlocal initial_length
            hidden = args[0] if args else kwargs["hidden_states"]
            initial_length = hidden.shape[1]
            lengths.append(initial_length)
            boundaries.append(select(hidden))

        def exit_layer(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            lengths.append(hidden.shape[1])
            boundaries.append(select(hidden))

        try:
            handles.append(self.layers[0].register_forward_pre_hook(entry, with_kwargs=True))
            handles.extend(layer.register_forward_hook(exit_layer) for layer in self.layers)
            with torch.no_grad():
                output = forward()
                if len(boundaries) != len(self.layers) + 1:
                    raise RuntimeError("native forward must call each text layer exactly once")
                if output.logits.shape[1] == 1:
                    if not bool((positions == initial_length - 1).all()):
                        raise ValueError("last-row logits cannot verify a different probe position")
                    native = output.logits[:, 0].detach()
                else:
                    native = select(output.logits)
                final_logits = self.project(boundaries[-1])
                torch.testing.assert_close(final_logits, native, atol=atol, rtol=rtol)
                final_logp = final_logits.double().log_softmax(dim=-1)
                entropy, kl = [], []
                for index, hidden in enumerate(boundaries):
                    logits = final_logits if index == len(self.layers) else self.project(hidden)
                    logp = logits.double().log_softmax(dim=-1)
                    probabilities = logp.exp()
                    entropy.append(-(probabilities * logp).sum(dim=-1).cpu())
                    kl.append((probabilities * (logp - final_logp)).sum(dim=-1).cpu())
            return output, {
                "entropy": torch.stack(entropy), "kl_to_final": torch.stack(kl),
                "projection_max_abs": float((final_logits.float() - native.float()).abs().max()),
                "native_logits": native.cpu(), "raw_boundaries": boundaries,
                "boundary_sequence_lengths": lengths,
                "final_logit_softcapping": self.final_logit_softcapping,
            }
        finally:
            for handle in handles:
                handle.remove()


def _check_single_native(model, input_ids, attention_mask):
    if model.training:
        raise ValueError("native probe requires model.eval()")
    if input_ids.shape != attention_mask.shape or input_ids.shape[0] != 1:
        raise ValueError("native acquisition requires one matching ID/mask row")
    if not bool(attention_mask.bool().all()):
        raise ValueError("native acquisition requires one unpadded example")


def generate_native_with_p0(model, probe, input_ids, attention_mask, *,
                            max_new_tokens, eos_token_ids, suppress_token_ids=(),
                            step_observer=None, **tolerances):
    """Native eager cached greedy decoding with direct P0 from that trajectory.

    The frozen generation_config suppression is applied only to argmax. Both
    probes and the optional step observer see raw, softcapped model logits.
    A fresh cache is created by the native model at every invocation.
    """
    import torch
    _check_single_native(model, input_ids, attention_mask)
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    with torch.no_grad():
        output, p0 = probe.capture(lambda: model(input_ids=input_ids,
            attention_mask=attention_mask, use_cache=True, logits_to_keep=1),
            last_attention_valid(attention_mask), **tolerances)
        generated, mask = [], attention_mask
        for _ in range(max_new_tokens):
            raw_logits = output.logits[:, -1]
            if step_observer is not None:
                step_observer(len(generated), raw_logits)
            scores = raw_logits.clone()
            if suppress_token_ids:
                scores[:, list(suppress_token_ids)] = -torch.inf
            token = int(scores[0].argmax())
            generated.append(token)
            if token in eos_token_ids:
                return {"generated_ids": generated, "p0": p0, "truncated": False,
                        "stop_reason": "eos", "terminal_token_id": token}
            if len(generated) < max_new_tokens:
                mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
                output = model(input_ids=input_ids.new_tensor([[token]]),
                    attention_mask=mask, past_key_values=output.past_key_values,
                    use_cache=True, logits_to_keep=1)
    return {"generated_ids": generated, "p0": p0, "truncated": True,
            "stop_reason": "max_new_tokens", "terminal_token_id": None}


def replay_answer_probe(model, probe, input_ids, attention_mask, generated_ids,
                        anchor, **tolerances):
    """Replay exact generated IDs through the native incremental cache path."""
    import torch
    if anchor.status != "ok":
        return None
    _check_single_native(model, input_ids, attention_mask)
    index = anchor.token_index
    if index is None or not 0 <= index < len(generated_ids):
        raise ValueError("anchor outside generated token IDs")
    with torch.no_grad():
        forward = lambda: model(input_ids=input_ids, attention_mask=attention_mask,
                                use_cache=True, logits_to_keep=1)
        if index == 0:
            return probe.capture(forward, last_attention_valid(attention_mask), **tolerances)[1]
        output, mask = forward(), attention_mask
        for step in range(index):
            mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
            def forward_step():
                return model(input_ids=input_ids.new_tensor([[generated_ids[step]]]),
                    attention_mask=mask, past_key_values=output.past_key_values,
                    use_cache=True, logits_to_keep=1)
            if step == index - 1:
                return probe.capture(forward_step, input_ids.new_zeros((1,)), **tolerances)[1]
            output = forward_step()
