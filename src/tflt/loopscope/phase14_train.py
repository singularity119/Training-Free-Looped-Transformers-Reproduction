"""Cloud-only, single-GPU Gate B calibration, resource probe and fixed pilot.

Each invocation loads the initial snapshot anew. Orchestration of the eighteen
pilots and platform resource accounting belongs to the executor, not this file.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

from .phase14_loss import (calibrated_beta, lr_sequence, normalized_objective,
                          residual_diagnostics, residual_penalty_sums,
                          select_prompt_positions)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_rows(data_root, format_root, mode, natural_count=96):
    """Read only token/membership columns, never log row content."""
    import pyarrow.parquet as pq
    data_root, format_root = Path(data_root), Path(format_root)
    ids = {"calibration": json.loads((data_root / "calibration128_ids.json").read_text()),
           "dev": json.loads((data_root / "dev_ids.json").read_text()),
           "pilot": json.loads((format_root / "prefix1m_ids.json").read_text()) if mode == "pilot" else []}
    if len(ids["calibration"]) != 128 or len(ids["dev"]) != 1500:
        raise ValueError("FROZEN_CALIBRATION_DEV_COUNTS")
    wanted = set(ids["calibration"])
    if mode == "pilot":
        wanted.update(ids["dev"])
        wanted.update(ids["pilot"])
    elif mode in {"resource", "microbatch_probe"}:
        train = set(json.loads((data_root / "train_ids.json").read_text()))
        longest = None
        with (data_root / "eligible_metadata.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["id"] in train and (longest is None or row["total_tokens"] > longest["total_tokens"]):
                    longest = row
        ids["resource"] = [longest["id"]]
        wanted.add(longest["id"])
        if mode == "microbatch_probe":
            ids["natural"] = json.loads((format_root / "prefix1m_ids.json").read_text())[:natural_count]
            if len(ids["natural"]) != natural_count:
                raise ValueError("NATURAL_PROBE_PREFIX_TOO_SHORT")
            wanted.update(ids["natural"])
    columns = ["id", "input_ids", "labels", "attention_mask", "prompt_tokens", "supervised_tokens", "total_tokens"]
    rows = {}
    for batch in pq.ParquetFile(data_root / "eligible.parquet").iter_batches(batch_size=128, columns=columns):
        for row in batch.to_pylist():
            if row["id"] in wanted:
                rows[row["id"]] = row
    if set(rows) != wanted:
        raise ValueError("MISSING_REQUIRED_DATA_IDENTITIES")
    if mode == "pilot":
        with (format_root / "segments.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["id"] in rows:
                    rows[row["id"]]["segment_ids"] = row["segment_ids"]
        if any("segment_ids" not in rows[i] for i in ids["dev"]):
            raise ValueError("MISSING_DEV_SEGMENT_SIDECAR")
    return rows, ids


def chunked_ce(model, hidden, labels, segment_ids=None, chunk_size=64):
    """Checkpoint each LM-head/CE chunk: never retain a full L×vocab graph."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    target = labels[:, 1:].reshape(-1)
    h = hidden[:, :-1].reshape(-1, hidden.shape[-1])
    selected = target.ne(-100).nonzero(as_tuple=False).flatten()
    if not selected.numel():
        raise ValueError("NO_SUPERVISED_CAUSAL_TARGETS")
    total = hidden.new_zeros((), dtype=torch.float32)
    segment_sums = {i: 0.0 for i in range(4)}
    segment_counts = {i: 0 for i in range(4)}
    segment_flat = segment_ids[:, 1:].reshape(-1) if segment_ids is not None else None
    for begin in range(0, selected.numel(), chunk_size):
        pos = selected[begin:begin + chunk_size]
        chunk_h, chunk_y = h[pos], target[pos]

        def head_loss(x, y):
            return F.cross_entropy(model.base.lm_head(x).float(), y, reduction="none")

        losses = (checkpoint(head_loss, chunk_h, chunk_y, use_reentrant=False)
                  if torch.is_grad_enabled() else head_loss(chunk_h, chunk_y))
        total = total + losses.sum()
        if segment_flat is not None:
            codes = segment_flat[pos]
            for code in range(4):
                mask = codes.eq(code)
                segment_sums[code] += float(losses.detach()[mask].sum().item())
                segment_counts[code] += int(mask.sum().item())
    return total, int(selected.numel()), segment_sums, segment_counts


def prepare(row, specials, device):
    import torch
    positions = select_prompt_positions(row["input_ids"], row["attention_mask"], row["prompt_tokens"], specials)
    tensors = {key: torch.tensor([row[key]], dtype=torch.long, device=device)
               for key in ("input_ids", "attention_mask", "labels")}
    tensors["prompt_positions"] = [torch.tensor(positions, device=device)]
    return tensors


def prepare_batch(batch_rows, specials, device, pad_to=None):
    """Right-pad independent examples; preserve original order and prompt indices."""
    import torch
    length = max(len(row["input_ids"]) for row in batch_rows)
    if pad_to is not None:
        length = max(length, pad_to)
    tensors = {}
    for key, fill in (("input_ids", 0), ("attention_mask", 0), ("labels", -100)):
        tensors[key] = torch.tensor([row[key] + [fill] * (length - len(row[key]))
                                     for row in batch_rows], dtype=torch.long, device=device)
    tensors["prompt_positions"] = [torch.tensor(select_prompt_positions(
        row["input_ids"], row["attention_mask"], row["prompt_tokens"], specials),
        dtype=torch.long, device=device) for row in batch_rows]
    return tensors


def forward_batch(model, batch_rows, specials, chunk_size, pad_to=None):
    tensors = prepare_batch(batch_rows, specials, next(model.parameters()).device, pad_to)
    result = model(tensors["input_ids"], attention_mask=tensors["attention_mask"],
                   prompt_positions=tensors["prompt_positions"], use_cache=False,
                   past_key_values=None, return_logits=False)
    return result, chunked_ce(model, result["hidden_states"], tensors["labels"], chunk_size=chunk_size)


def forward_row(model, row, specials, chunk_size, with_ce=True, with_segments=False):
    import torch
    t = prepare(row, specials, next(model.parameters()).device)
    result = model(t["input_ids"], attention_mask=t["attention_mask"],
                   prompt_positions=t["prompt_positions"], use_cache=False,
                   past_key_values=None, return_logits=False)
    if not with_ce:
        return result, None
    segments = (torch.tensor([row["segment_ids"]], device=t["labels"].device)
                if with_segments else None)
    ce = chunked_ce(model, result["hidden_states"], t["labels"], segments, chunk_size)
    return result, ce


def representative_parameters(model):
    """Fixed named groups; snapshots on CPU, never extra full GPU state."""
    names = ["base.model.embed_tokens.weight", "base.model.norm.weight"]
    for index in (0, 15, 18, len(model.base.model.layers) - 1):
        names.extend([f"base.model.layers.{index}.self_attn.o_proj.weight",
                      f"base.model.layers.{index}.mlp.down_proj.weight"])
    parameters = dict(model.named_parameters())
    selected = {}
    for name in names:
        actual = name if name in parameters else name.removesuffix(".weight") + ".base.weight"
        if actual in parameters:
            selected[actual] = parameters[actual]
    for n, p in parameters.items():
        if (".15." in n or ".18." in n) and (".lora_A" in n or ".lora_B" in n):
            selected[n] = p
    return selected


def parameter_report(model, initial):
    result = {}
    for name, p in representative_parameters(model).items():
        now = p.detach().cpu().float()
        before = initial[name]
        norm = float(now.norm().item())
        initial_norm = float(before.norm().item())
        delta = float((now - before).norm().item())
        result[name] = {"norm": norm, "initial_norm": initial_norm, "absolute_change": delta,
                        "relative_change": delta / initial_norm if initial_norm else None,
                        "trainable": p.requires_grad}
    return result


def scale_diagnostics(model, rows, ids, specials, chunk_size, progress=None):
    import torch
    model.eval()
    sums, counts = {}, {}
    energy_sum, energy_count = 0.0, 0
    with torch.no_grad():
        for index, identity in enumerate(ids):
            result, _ = forward_row(model, rows[identity], specials, chunk_size, with_ce=False)
            for iteration, (hs, rs) in enumerate(zip(result["loop_inputs"], result["residuals"])):
                for h, r in zip(hs, rs):
                    d = residual_diagnostics(h, r)
                    energy_sum += d["r_energy_per_position"]
                    energy_count += 1
                    for key, value in d.items():
                        label = f"round{iteration}.{key}"
                        if value is not None:
                            sums[label] = sums.get(label, 0.0) + value
                            counts[label] = counts.get(label, 0) + 1
            if progress:
                progress("diagnostics", index + 1, len(ids))
    return {"means": {key: sums[key] / counts[key] for key in sums},
            "defined_counts": counts, "sample_rounds": energy_count,
            "mean_residual_energy": energy_sum / energy_count}


def gradient_group(name):
    for index in range(15, 19):
        if f".layers.{index}." in name:
            return "window"
    return "outside_window"


def calibration(model, rows, ids, specials, chunk_size, s_ref, progress):
    """Accumulate each global calibration gradient in FP32 CPU buffers.

    Missing gradients contribute zero on the identical deduplicated trainable
    parameter domain, before clipping/Adam. No optimizer step is performed.
    """
    import torch
    model.train()
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    token_count = sum(rows[i]["supervised_tokens"] for i in ids)
    norms = {}
    for kind in ("CE", "SP", "FROB"):
        accumulated = {n: torch.zeros_like(p, dtype=torch.float32, device="cpu") for n, p in params}
        for index, identity in enumerate(ids):
            model.zero_grad(set_to_none=True)
            out, ce = forward_row(model, rows[identity], specials, chunk_size, with_ce=kind == "CE")
            if kind == "CE":
                loss = ce[0] / token_count
            else:
                reg, count = residual_penalty_sums(out["residuals"], s_ref, kind)
                if count != 2:
                    raise ValueError("CALIBRATION_K2_REQUIRED")
                loss = reg / (len(ids) * 2)
            loss.backward()
            for n, p in params:
                if p.grad is not None:
                    accumulated[n].add_(p.grad.detach().cpu().float())
            progress(f"calibration_{kind}", index + 1, len(ids))
            del out, ce, loss
        squared = {"all": 0.0, "window": 0.0, "outside_window": 0.0}
        for n, g in accumulated.items():
            value = float(g.square().sum().item())
            squared["all"] += value
            squared[gradient_group(n)] += value
        norms[kind] = {key: math.sqrt(value) for key, value in squared.items()}
        del accumulated
    model.zero_grad(set_to_none=True)
    betas = {kind: {str(r): calibrated_beta(norms["CE"]["all"], norms[kind]["all"], r)
                    for r in (0.01, 0.10)} for kind in ("SP", "FROB")}
    ratios = {kind: {group: norms[kind][group] / norms["CE"][group] if norms["CE"][group] else None
                     for group in norms[kind]} for kind in ("SP", "FROB")}
    return {"s_ref": s_ref, "gradient_norms": norms, "unweighted_reg_over_ce": ratios,
            "betas": betas, "samples": len(ids), "supervised_tokens": token_count,
            "domain": "all_deduplicated_trainable_parameters_missing_grad_is_zero",
            "gradient_accumulator_dtype": "float32_cpu"}


def evaluate(model, rows, ids, specials, chunk_size, progress):
    import torch
    model.eval()
    sums = {i: 0.0 for i in range(4)}
    counts = {i: 0 for i in range(4)}
    total_sum, total_count = 0.0, 0
    with torch.no_grad():
        for index, identity in enumerate(ids):
            _, ce = forward_row(model, rows[identity], specials, chunk_size, with_segments=True)
            total_sum += float(ce[0].item())
            total_count += ce[1]
            for code in range(4):
                sums[code] += ce[2][code]
                counts[code] += ce[3][code]
            progress("dev", index + 1, len(ids))
    names = {0: "unmapped", 1: "original_answer", 2: "appended_final", 3: "eos"}
    return {"samples": len(ids), "ce_sum": total_sum, "tokens": total_count,
            "token_weighted_ce": total_sum / total_count,
            "segments": {names[k]: {"ce_sum": sums[k], "tokens": counts[k],
                                     "ce": sums[k] / counts[k] if counts[k] else None} for k in counts}}


class FP32MasterAdamW:
    """Explicit mixed precision AdamW with persistent CPU FP32 master weights.

    BF16 model gradients accumulate over the effective batch. They are copied
    once to FP32 CPU gradients, clipped once over the complete parameter domain,
    then used by ordinary AdamW. Masters are never reconstructed from rounded
    BF16 model weights between updates. Frozen model parameters are excluded.
    """

    def __init__(self, parameters, lr):
        import torch
        self.parameters = list(parameters)
        if len({id(p) for p in self.parameters}) != len(self.parameters):
            raise ValueError("MASTER_OPTIMIZER_PARAMETER_ALIAS")
        self.masters = [torch.nn.Parameter(p.detach().to(device="cpu", dtype=torch.float32).clone())
                        for p in self.parameters]
        self.optimizer = torch.optim.AdamW(self.masters, lr=lr, betas=(0.9, 0.999),
                                           eps=1e-8, weight_decay=0.0, foreach=False)

    def zero_grad(self):
        self.optimizer.zero_grad(set_to_none=True)
        for p in self.parameters:
            p.grad = None

    def step(self, lr):
        import torch
        for p, master in zip(self.parameters, self.masters):
            master.grad = (p.grad.detach().to(device="cpu", dtype=torch.float32)
                           if p.grad is not None else None)
            p.grad = None
        norm = torch.nn.utils.clip_grad_norm_(self.masters, 1.0, error_if_nonfinite=True, foreach=False)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        with torch.no_grad():
            for p, master in zip(self.parameters, self.masters):
                p.copy_(master)
        return float(norm.item())

    def metadata(self):
        import torch
        return {"optimizer": "torch.optim.AdamW_CPU_FP32_master",
                "optimizer_state_dtypes": sorted({str(value.dtype) for state in self.optimizer.state.values()
                    for value in state.values() if torch.is_tensor(value)}),
                "master_dtype": "float32", "master_device": "cpu",
                "optimizer_state_device": "cpu", "gradient_clip_dtype": "float32",
                "gradient_clip_domain": "all_deduplicated_trainable_parameters",
                "model_dtype": "bfloat16", "model_gradient_accumulation_dtype": "bfloat16"}


def numerical_preflight(device="cuda"):
    """Tiny synthetic CUDA checks; no real data, model download or local torch run.

    FP32 head arithmetic isolates chunk/checkpoint correctness. The master test
    deliberately uses BF16 forward weights and low LR=1e-5 over 256 updates.
    """
    if sys.platform == "darwin":
        raise ValueError("CLOUD_GPU_EXECUTION_REQUIRED")
    import torch
    import torch.nn.functional as F
    from types import SimpleNamespace
    torch.manual_seed(1401)
    head = torch.nn.Linear(7, 11, bias=False, device=device, dtype=torch.float32)
    model = SimpleNamespace(base=SimpleNamespace(lm_head=head))
    hidden = torch.randn(2, 9, 7, device=device, requires_grad=True)
    labels = torch.randint(0, 11, (2, 9), device=device)
    labels[:, :3] = -100
    labels[1, -2:] = -100
    direct = F.cross_entropy(head(hidden[:, :-1]).reshape(-1, 11), labels[:, 1:].reshape(-1),
                             reduction="sum", ignore_index=-100)
    direct_grad = torch.autograd.grad(direct, (hidden, head.weight))
    chunked, count, _, _ = chunked_ce(model, hidden, labels, chunk_size=3)
    chunk_grad = torch.autograd.grad(chunked, (hidden, head.weight))
    torch.testing.assert_close(chunked, direct, atol=1e-5, rtol=1e-6)
    for actual, expected in zip(chunk_grad, direct_grad):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    residual = torch.diag(torch.tensor([3.0, 4.0], device=device)).requires_grad_()
    residual_checks = {}
    for kind, expected in (("SP", 4.0), ("FROB", 6.25)):
        penalty, count_rounds = residual_penalty_sums(((residual,), (residual,)), 2.0, kind)
        mean_penalty = penalty / count_rounds
        torch.testing.assert_close(mean_penalty, torch.tensor(expected, device=device), atol=1e-6, rtol=1e-6)
        if count_rounds != 2:
            raise ValueError("RESIDUAL_TWO_ROUND_NORMALIZATION_FAILED")
        scaled, scaled_count = residual_penalty_sums(((2 * residual,), (2 * residual,)), 2.0, kind)
        reference_scaled, reference_count = residual_penalty_sums(((residual,), (residual,)), 4.0, kind)
        torch.testing.assert_close(scaled / scaled_count, mean_penalty * 4, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(reference_scaled / reference_count, mean_penalty / 2, atol=1e-6, rtol=1e-6)
        gradient = torch.autograd.grad(mean_penalty, residual)[0]
        if not torch.isfinite(gradient).all() or not gradient.abs().sum() > 0:
            raise ValueError("RESIDUAL_AUTOGRAD_FAILED")
        residual_checks[kind] = {"mean_penalty": float(mean_penalty.item()),
                                 "sample_round_count": count_rounds,
                                 "gradient_norm": float(gradient.norm().item()),
                                 "residual_double_multiplier": 4.0, "s_ref_double_multiplier": 0.5}
    p = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.bfloat16, device=device))
    optimizer = FP32MasterAdamW([p], lr=1e-5)
    for _ in range(256):
        optimizer.zero_grad()
        p.grad = torch.ones_like(p)
        optimizer.step(1e-5)
    master_value = float(optimizer.masters[0].item())
    model_value = float(p.item())
    if not (0.9973 < master_value < 0.9976 and model_value < 1.0):
        raise ValueError("MASTER_LOW_LR_INCREMENTS_NOT_PRESERVED")
    result = {"chunked_ce_loss_abs_error": float((chunked - direct).abs().item()),
              "chunked_ce_grad_max_abs_errors": [float((a - b).abs().max().item())
                                                   for a, b in zip(chunk_grad, direct_grad)],
              "supervised_tokens": count, "low_lr_updates": 256,
              "low_lr_master_value": master_value, "low_lr_bf16_model_value": model_value,
              "analytic_residuals": residual_checks,
              "tolerances": {"loss_atol": 1e-5, "loss_rtol": 1e-6,
                             "grad_atol": 2e-6, "grad_rtol": 2e-5},
              **optimizer.metadata()}
    return result


def microbatch_alignment(model, config, sample_count=32, *, fp32_accumulate=False, enforce=True):
    """Real-weight, unequal-length synthetic examples, including an underfilled batch."""
    import torch
    model.train()
    rows = []
    microbatch = config.get("microbatch", 2)
    lengths = [17 if i % 2 == 0 else 23 for i in range(sample_count)]
    for length in lengths:
        ids = [101 + 19 * i for i in range(length)]
        rows.append({"input_ids": ids, "attention_mask": [1] * length,
                     "labels": [-100] * 9 + ids[9:], "prompt_tokens": 9,
                     "supervised_tokens": length - 9, "total_tokens": length})
    denominator = sum(row["supervised_tokens"] for row in rows)
    params = model.trainable_parameters()

    def backward(groups):
        for p in params:
            p.grad = None
        value = 0.0
        accumulated = [None] * len(params)
        for group in groups:
            out, ce = forward_batch(model, group, [], config.get("ce_chunk_size", 64),
                                    max(lengths) if config.get("diagnostic_equal_padding") else None)
            if ce[1] != sum(row["supervised_tokens"] for row in group):
                raise AssertionError("MICROBATCH_ALIGNMENT_TOKEN_COUNT")
            reg = None
            if config["loss"] != "CE":
                reg, count = residual_penalty_sums(out["residuals"], config["s_ref"], config["loss"])
                if count != len(group) * 2:
                    raise AssertionError("MICROBATCH_ALIGNMENT_REG_COUNT")
            loss = normalized_objective(ce[0], reg, denominator, sample_count * 2, config.get("beta", 0.0))
            value += float(loss.detach())
            loss.backward()
            if fp32_accumulate:
                for index, p in enumerate(params):
                    if p.grad is not None:
                        grad = p.grad.detach().cpu().float()
                        if accumulated[index] is None:
                            accumulated[index] = grad
                        else:
                            accumulated[index].add_(grad)
                        p.grad = None
        gradients = (accumulated if fp32_accumulate else
                     [p.grad.detach().cpu().clone() if p.grad is not None else None for p in params])
        return value, gradients

    serial_loss, reference = backward([[row] for row in rows])
    batch_loss, actual = backward([rows[i:i + microbatch] for i in range(0, sample_count, microbatch)])
    norm2, delta2 = 0.0, 0.0
    for after, before in zip(actual, reference):
        if before is None and after is None:
            continue
        if before is None or after is None:
            raise AssertionError("MICROBATCH_ALIGNMENT_GRAD_DOMAIN")
        before = before.float()
        after = after.float()
        norm2 += float(before.square().sum())
        delta2 += float((after - before).square().sum())
    relative = math.sqrt(delta2 / norm2) if norm2 else None
    result = {"synthetic_samples": sample_count, "lengths": lengths,
              "microbatch": microbatch, "supervised_tokens": denominator,
              "gradient_accumulation": "FP32_CPU_diagnostic_only" if fp32_accumulate else "BF16_original",
              "equal_padding": config.get("diagnostic_equal_padding", False),
              "model_dtype": str(next(model.parameters()).dtype),
              "serial_loss": serial_loss, "batch_loss": batch_loss,
              "gradient_relative_l2": relative, "gradient_absolute_l2": math.sqrt(delta2),
              "tolerances": {"loss_atol": 0.002, "loss_rtol": 0.002,
                             "gradient_relative_l2": 0.02, "gradient_absolute_l2": 1e-5}}
    for p in params:
        p.grad = None
    result["loss_pass"] = math.isclose(serial_loss, batch_loss, abs_tol=0.002, rel_tol=0.002)
    result["gradient_pass"] = math.sqrt(delta2) <= 1e-5 or (relative is not None and relative <= 0.02)
    if enforce and not result["loss_pass"]:
        raise AssertionError("MICROBATCH_ALIGNMENT_LOSS:" + json.dumps(result))
    if enforce and not result["gradient_pass"]:
        raise AssertionError("MICROBATCH_ALIGNMENT_GRAD:" + json.dumps(result))
    return result


def train_updates(model, rows, identities, specials, config, output, progress):
    import torch
    model.train()
    engineering = config["mode"] == "microbatch_probe"
    effective_batch = config.get("engineering_batch_size", 32) if engineering else 32
    microbatch = config.get("microbatch", 1)
    if not isinstance(microbatch, int) or microbatch < 1 or effective_batch % microbatch:
        raise ValueError("MICROBATCH_MUST_DIVIDE_EFFECTIVE_BATCH")
    params = model.trainable_parameters()
    optimizer = FP32MasterAdamW(params, lr=config["lr"])
    schedule = ([config["lr"]] * math.ceil(len(identities) / effective_batch) if engineering else
                lr_sequence(len(identities), config["lr"]))
    write_json(output / "learning_rates.json", schedule)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    consumed_tokens = consumed_total = 0
    records = []
    for step, begin in enumerate(range(0, len(identities), effective_batch)):
        torch.cuda.synchronize()
        step_start = time.monotonic()
        batch_ids = identities[begin:begin + effective_batch]
        denominator = sum(rows[i]["supervised_tokens"] for i in batch_ids)
        optimizer.zero_grad()
        ce_sum, reg_sum = 0.0, 0.0
        padded_tokens = effective_tokens = 0
        for index in range(0, len(batch_ids), microbatch):
            micro_rows = [rows[identity] for identity in batch_ids[index:index + microbatch]]
            padded_tokens += max(len(row["input_ids"]) for row in micro_rows) * len(micro_rows)
            effective_tokens += sum(row["total_tokens"] for row in micro_rows)
            out, ce = (forward_row(model, micro_rows[0], specials, config.get("ce_chunk_size", 64))
                       if microbatch == 1 else
                       forward_batch(model, micro_rows, specials, config.get("ce_chunk_size", 64)))
            if ce[1] != sum(row["supervised_tokens"] for row in micro_rows):
                raise ValueError("SHIFTED_SUPERVISION_COUNT_MISMATCH")
            reg = None
            if config["loss"] != "CE":
                reg, count = residual_penalty_sums(out["residuals"], config["s_ref"], config["loss"])
                if count != 2 * len(micro_rows):
                    raise ValueError("TRAIN_K2_REQUIRED")
                reg_sum += float(reg.detach().item())
            loss = normalized_objective(ce[0], reg, denominator, len(batch_ids) * 2,
                                        config.get("beta", 0.0))
            if not torch.isfinite(loss):
                raise ValueError("NONFINITE_TRAIN_LOSS")
            loss.backward()
            ce_sum += float(ce[0].detach().item())
            consumed_tokens += ce[1]
            consumed_total += sum(row["total_tokens"] for row in micro_rows)
            progress("training_backward", step, len(schedule), supervised_tokens=consumed_tokens,
                     microstep=index // microbatch + 1,
                     microsteps=math.ceil(len(batch_ids) / microbatch))
            del out, ce, loss, reg
        torch.cuda.synchronize()
        optimizer_started = time.monotonic()
        norm = optimizer.step(schedule[step])
        torch.cuda.synchronize()
        optimizer_seconds = time.monotonic() - optimizer_started
        update_seconds = time.monotonic() - step_start
        elapsed = time.monotonic() - started
        record = {"update": step + 1, "samples": len(batch_ids), "lr": schedule[step],
                  "ce": ce_sum / denominator, "regularizer": reg_sum / (len(batch_ids) * 2),
                  "gradient_norm_before_clip": norm, "supervised_tokens": consumed_tokens,
                  "total_tokens": consumed_total, "seconds": elapsed,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        if engineering:
            import resource
            free, total_memory = torch.cuda.mem_get_info()
            record.update(update_seconds=update_seconds, optimizer_transfer_seconds=optimizer_seconds,
                          valid_tokens=effective_tokens, padded_tokens=padded_tokens,
                          padding_fraction=1 - effective_tokens / padded_tokens,
                          supervised_tokens_per_second=denominator / update_seconds,
                          valid_tokens_per_second=effective_tokens / update_seconds,
                          device_used_bytes=total_memory - free, device_free_bytes=free,
                          cpu_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        records.append(record)
        with (output / "updates.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        progress("training_update", step + 1, len(schedule), supervised_tokens=consumed_tokens)
    optimizer_metadata = optimizer.metadata()
    del optimizer
    return {"updates": len(records), "samples": len(identities), "supervised_tokens": consumed_tokens,
            "total_tokens": consumed_total, "seconds": time.monotonic() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            **optimizer_metadata,
            "effective_batch": effective_batch, "microbatch": microbatch,
            "accumulation_steps_full_batch": effective_batch // microbatch, "oom_count": 0,
            **({"update_metrics": records, "engineering_constant_nonzero_lr": config["lr"]}
               if engineering else {})}


def run(config):
    if sys.platform == "darwin":
        raise ValueError("CLOUD_GPU_EXECUTION_REQUIRED")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .phase14_model import Phase14LoopModel
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("RUNNER_REQUIRES_EXACTLY_ONE_VISIBLE_GPU")
    mode = config["mode"]
    if mode not in {"calibration", "pilot", "resource", "microbatch_probe", "microbatch_check", "microbatch_diagnose", "microbatch_shape_diagnose"}:
        raise ValueError("UNKNOWN_RUNNER_MODE")
    output = Path(config["output_root"])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    start = time.monotonic()

    def progress(stage, completed, total, **extra):
        write_json(output / "progress.json", {"stage": stage, "completed": completed,
                   "total": total, "unix_time": time.time(), "elapsed_seconds": time.monotonic() - start, **extra})

    progress("loading", 0, 1)
    torch.manual_seed(1401)
    torch.cuda.manual_seed_all(1401)
    tokenizer = AutoTokenizer.from_pretrained(str(Path(config["data_root"]) / "tokenizer"), local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(config["model_path"], torch_dtype=torch.bfloat16,
                 attn_implementation="sdpa", local_files_only=True).cuda()
    model = Phase14LoopModel(base, scope=config["scope"], checkpoint_layers=config.get("checkpoint_layers", True))
    if mode == "microbatch_shape_diagnose":
        checks = {}
        for variant in ("bf16_equal_padding", "fp32_model"):
            if variant == "fp32_model":
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                model.float()
            check_config = dict(config, loss="CE", beta=0.0,
                                diagnostic_equal_padding=variant == "bf16_equal_padding")
            for size in (2, 3):
                checks[f"{variant}_samples{size}"] = microbatch_alignment(
                    model, check_config, size, fp32_accumulate=True, enforce=False)
                write_json(output / "alignment_progress.json", checks)
        result = {"checks": checks, "diagnostic_only": True,
                  "elapsed_seconds_total": time.monotonic() - start}
        write_json(output / "result.json", result)
        return result
    if mode in {"microbatch_check", "microbatch_diagnose"}:
        checks = {}
        diagnostic = mode == "microbatch_diagnose"
        for loss in (("CE",) if diagnostic else ("CE", "SP", "FROB")):
            check_config = dict(config, loss=loss, beta=config["betas"].get(loss, 0.0))
            for size in ((2, 3, 32) if diagnostic else (32, 3)):
                for fp32 in ((False, True) if diagnostic else (False,)):
                    checks[f"{loss}_samples{size}_fp32acc{fp32}"] = microbatch_alignment(
                        model, check_config, size, fp32_accumulate=fp32, enforce=not diagnostic)
                    write_json(output / "alignment_progress.json", checks)
        result = {"checks": checks, "scope": config["scope"], "microbatch": config["microbatch"],
                  "elapsed_seconds_total": time.monotonic() - start, "diagnostic_only": diagnostic}
        write_json(output / "result.json", result)
        return result
    if config.get("check_microbatch_alignment", False):
        write_json(output / "microbatch_alignment.json", microbatch_alignment(model, config))
    write_json(output / "parameters.json", model.parameter_manifest())
    rows, ids = load_rows(config["data_root"], config["format_root"], mode,
                         natural_count=config.get("natural_count", 96))
    specials = tokenizer.all_special_ids
    initial = {n: p.detach().cpu().float().clone() for n, p in representative_parameters(model).items()}
    device = torch.cuda.get_device_properties(0)
    environment = {"torch": torch.__version__, "cuda": torch.version.cuda,
                   "device": device.name, "device_memory_bytes": device.total_memory,
                   "seed": 1401, "trainable_numel": sum(p.numel() for p in model.trainable_parameters()),
                   "trainable_objects": len(model.trainable_parameters()),
                   "parameter_dtype": "bfloat16", "gradient_accumulation_dtype": "bfloat16"}
    write_json(output / "environment.json", environment)
    chunk = config.get("ce_chunk_size", 64)
    initial_scale = (scale_diagnostics(model, rows, ids["calibration"], specials, chunk, progress)
                     if mode not in {"resource", "microbatch_probe"} else None)
    write_json(output / "initial_diagnostics.json", {"scale": initial_scale, "parameters": parameter_report(model, initial)})
    if mode == "calibration":
        s_ref = config.get("s_ref")
        if s_ref is None:
            s_ref = initial_scale["mean_residual_energy"]
        if not math.isfinite(s_ref) or s_ref <= 0:
            raise ValueError("NONPOSITIVE_OR_NONFINITE_S_REF")
        result = calibration(model, rows, ids["calibration"], specials, chunk, s_ref, progress)
    else:
        if mode == "microbatch_probe":
            members = (ids["resource"] * (2 * config.get("engineering_batch_size", 32))
                       if config["probe_shape"] == "capacity" else ids["natural"])
        elif mode == "resource":
            # One complete effective batch at the actual longest accepted train
            # sequence. Repetition is engineering-only, never pilot membership.
            members = ids["resource"] * 32
        else:
            members = ids["pilot"]
        result = train_updates(model, rows, members, specials, config, output, progress)
        result["parameter_changes"] = parameter_report(model, initial)
        if mode == "pilot":
            model.save_checkpoint(output / "checkpoint", metadata=config)
            result["dev"] = evaluate(model, rows, ids["dev"], specials, chunk, progress)
            result["final_scale"] = scale_diagnostics(model, rows, ids["calibration"], specials, chunk, progress)
        elif mode == "microbatch_probe":
            result["probe_shape"] = config["probe_shape"]
            result["longest_sequence"] = max(rows[i]["total_tokens"] for i in members)
            result["max_prompt_positions"] = max(len(select_prompt_positions(rows[i]["input_ids"],
                rows[i]["attention_mask"], rows[i]["prompt_tokens"], specials)) for i in members)
            result["device_memory_bytes"] = device.total_memory
        else:
            result["sequence_length"] = rows[ids["resource"][0]]["total_tokens"]
            result["prompt_positions"] = len(select_prompt_positions(rows[ids["resource"][0]]["input_ids"],
                    rows[ids["resource"][0]]["attention_mask"], rows[ids["resource"][0]]["prompt_tokens"], specials))
            model.save_checkpoint(output / "checkpoint", metadata=config)
    result["elapsed_seconds_total"] = time.monotonic() - start
    result["gpu_hours"] = result["elapsed_seconds_total"] / 3600
    write_json(output / "result.json", result)
    progress("complete", 1, 1)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    try:
        run(config)
    except Exception as error:
        output = Path(config["output_root"])
        if output.is_dir():
            import torch
            memory = {}
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                memory = {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                          "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                          "device_used_bytes": total - free, "device_memory_bytes": total}
            write_json(output / "failure.json", {"error_type": type(error).__name__,
                       "cuda_oom": "out of memory" in str(error).lower(), "unix_time": time.time(), **memory})
        raise


if __name__ == "__main__":
    main()
