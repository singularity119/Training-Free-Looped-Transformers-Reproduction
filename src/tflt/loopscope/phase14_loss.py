"""Phase 14 sums and explicit denominators; torch is imported only on use.

Residual inputs are unscaled G(H)-H, sampled separately per example and round.
No function here reads data, mutates model state, or performs distributed collectives.
"""
import math


SEGMENTS = {1: "original_answer", 2: "appended_final", 3: "eos", 0: "unmapped"}


def select_prompt_positions(input_ids, attention_mask, assistant_start,
                            special_token_ids, max_positions=64):
    """Return tensor-column positions; assistant_start includes any left padding."""
    if len(input_ids) != len(attention_mask):
        raise ValueError("input/mask length mismatch")
    if not 0 <= assistant_start <= len(input_ids) or max_positions < 1:
        raise ValueError("invalid prompt boundary or position cap")
    special = set(special_token_ids)
    eligible = [i for i in range(assistant_start)
                if attention_mask[i] and input_ids[i] not in special]
    n = len(eligible)
    if not n:
        raise ValueError("no valid non-special prompt positions")
    m = min(n, max_positions)
    return [eligible[0]] if m == 1 else [eligible[j * (n - 1) // (m - 1)] for j in range(m)]


def shortest_token_prefix(counts, budget=1_000_000):
    """Return (number of complete samples, actual supervised tokens)."""
    if budget < 1:
        raise ValueError("budget must be positive")
    total = 0
    for n, count in enumerate(counts, 1):
        if count < 1 or int(count) != count:
            raise ValueError("supervised token counts must be positive integers")
        total += count
        if total >= budget:
            return n, total
    raise ValueError("insufficient supervised tokens for prefix")


def lr_sequence(sample_count, peak, batch_size=32):
    """Freeze update-indexed LR, with inclusive warmup endpoints when W >= 2.

    W=1 means one peak update; T=1 is a peak-only engineering smoke.
    Otherwise the last update is exactly zero. There is no scheduler-step offset.
    """
    if sample_count < 1 or batch_size < 1 or not math.isfinite(peak) or peak <= 0:
        raise ValueError("invalid scheduler inputs")
    total = math.ceil(sample_count / batch_size)
    warmup = max(1, math.ceil(0.03 * total))
    if total == 1:
        return [float(peak)]
    values = ([float(peak)] if warmup == 1 else
              [peak * j / (warmup - 1) for j in range(warmup)])
    remaining = total - warmup
    values.extend(peak * 0.5 * (1 + math.cos(math.pi * j / remaining))
                  for j in range(1, remaining + 1))
    values[-1] = 0.0
    return values


def residual_penalty_sums(residuals, s_ref, kind):
    """Return sum over example×round and count, with FP32 differentiable SVD."""
    import torch
    if kind not in {"SP", "FROB"}:
        raise ValueError("regularizer must be SP or FROB")
    if not isinstance(s_ref, (int, float)) or not math.isfinite(s_ref) or s_ref <= 0:
        raise ValueError("s_ref must be a fixed positive finite scalar")
    terms = []
    for per_example in residuals:
        for residual in per_example:
            if residual.ndim != 2 or not 1 <= residual.shape[0] <= 64:
                raise ValueError("expected independently sampled m×d residual, 1<=m<=64")
            r = residual.float()
            energy = torch.linalg.svdvals(r)[0].square() if kind == "SP" else r.square().sum()
            terms.append(energy / (r.shape[0] * s_ref))
    if not terms:
        raise ValueError("empty residual sample/round population")
    return torch.stack(terms).sum(), len(terms)


def shifted_ce_sums(logits, labels, segment_ids=None):
    """Unnormalized causal CE. Segment IDs come from rendering, never text search.

    The main CE includes every nonignored shifted label even if diagnostics have
    an unmapped boundary. Callers may accumulate these sums across microbatches.
    """
    import torch
    import torch.nn.functional as F
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("expected logits B×L×V and matching labels B×L")
    target = labels[:, 1:]
    losses = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                             target.reshape(-1), reduction="none", ignore_index=-100).reshape_as(target)
    valid = target.ne(-100)
    result = {"sum": losses.sum(), "count": int(valid.sum().item()), "segments": {}}
    if segment_ids is not None:
        if segment_ids.shape != labels.shape:
            raise ValueError("segment IDs must match labels")
        segments = segment_ids[:, 1:]
        if bool(((segments < 0) | (segments > 3)).any().item()):
            raise ValueError("unknown diagnostic segment ID")
        for code, name in SEGMENTS.items():
            mask = valid & segments.eq(code)
            result["segments"][name] = {"sum": losses[mask].sum(), "count": int(mask.sum().item())}
    return result


def normalized_objective(ce_sum, reg_sum, global_tokens, global_sample_rounds,
                         beta=0.0, ddp_world_size=1):
    """Scale each local sum before backward; DDP averaging requires world size.

    Denominators cover the WHOLE effective batch across ranks and accumulation.
    Do not divide this result again by gradient-accumulation steps. For plain
    single-process or sum-reduced gradients ddp_world_size must remain one.
    """
    if global_tokens <= 0 or ddp_world_size < 1 or not math.isfinite(beta) or beta < 0:
        raise ValueError("invalid global normalization")
    loss = ce_sum / global_tokens
    if reg_sum is not None:
        if global_sample_rounds <= 0:
            raise ValueError("invalid regularizer denominator")
        loss = loss + beta * reg_sum / global_sample_rounds
    elif beta:
        raise ValueError("nonzero beta without regularizer")
    return loss * ddp_world_size


def calibrated_beta(ce_norm, reg_norm, target_ratio):
    """Norms must already use the same reduced, deduplicated trainable domain."""
    if any(not math.isfinite(v) or v <= 0 for v in (ce_norm, reg_norm, target_ratio)):
        raise ValueError("zero/nonfinite calibration norm: inspect gradient path")
    return target_ratio * ce_norm / reg_norm


def residual_diagnostics(hidden, residual):
    """Detached scalar diagnostics for one sampled example/round, no loss changes."""
    import torch
    if hidden.shape != residual.shape or hidden.ndim != 2 or hidden.shape[0] < 1:
        raise ValueError("diagnostic H/R shapes must agree")
    with torch.no_grad():
        h2 = float(hidden.float().square().sum().item())
        r = residual.float()
        r2 = float(r.square().sum().item())
        top = float(torch.linalg.svdvals(r)[0].square().item())
    return {"h_energy_per_position": h2 / hidden.shape[0],
            "r_energy_per_position": r2 / hidden.shape[0],
            "r_over_h_norm": math.sqrt(r2 / h2) if h2 else None,
            "top1_energy_fraction": top / r2 if r2 else None}
