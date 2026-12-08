#!/usr/bin/env python3
"""Synthetic real-weight GPU preflight; emits only aggregate evidence."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import transformers
from transformers import AutoModelForCausalLM

from tflt.loopscope.phase14_model import Phase14LoopModel
from tflt.loopscope.phase14_loss import residual_penalty_sums, shifted_ce_sums


TOLERANCES = {"logits_atol": 0.125, "logits_rtol": 0.02,
              "checkpoint_loss_atol": 0.002, "checkpoint_loss_rtol": 0.002,
              "checkpoint_gradient_relative_l2": 0.02,
              "checkpoint_gradient_absolute_l2": 1e-5}


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def synthetic(device="cuda"):
    # These are artificial integer IDs, never a real dataset or tokenizer output.
    ids = (torch.arange(48, device=device).reshape(2, 24) * 19 + 101).long()
    mask = torch.ones_like(ids)
    mask[1, :5] = 0
    ids[1, :5] = 0
    labels = ids.clone()
    labels[:, :16] = -100
    positions = [torch.tensor([1, 4, 8, 12], device=device),
                 torch.tensor([6, 8, 11, 14], device=device)]
    return ids, mask, labels, positions


def load_base(path):
    return AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map="cuda")


def compare(a, b, valid):
    a, b = a[valid].float(), b[valid].float()
    result = {"max_absolute_error": float((a - b).abs().max()),
              "rms_error": float((a - b).square().mean().sqrt()),
              "valid_positions": int(valid.sum()), "vocabulary": a.shape[-1]}
    result["allclose"] = bool(torch.allclose(a, b, atol=TOLERANCES["logits_atol"],
                                           rtol=TOLERANCES["logits_rtol"]))
    if not result["allclose"]:
        raise AssertionError(f"LOGITS_ALIGNMENT_FAILED {result}")
    return result


@torch.no_grad()
def alignment(model, ids, mask):
    model.eval()
    position_ids = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
    native = model.base(ids, attention_mask=mask, position_ids=position_ids,
                        use_cache=False, past_key_values=None).logits
    model.iterations = 1
    k1 = model(ids, attention_mask=mask)["logits"]
    result = {"native_k1": compare(native, k1, mask.bool())}
    del native, k1
    model.iterations = 2
    calls = [0 for _ in model.base.model.layers]
    hooks = []
    for index, layer in enumerate(model.base.model.layers):
        def count(_module, _inputs, _output, index=index):
            calls[index] += 1
        hooks.append(layer.register_forward_hook(count))
    try:
        whole = model(ids, attention_mask=mask)["logits"]
    finally:
        for hook in hooks:
            hook.remove()
    expected = [2 if model.window[0] <= i <= model.window[1] else 1 for i in range(len(calls))]
    if calls != expected:
        raise AssertionError("K2_LAYER_CALL_COUNT")
    result["layer_calls"] = calls
    for name, step in (("chunks", 7), ("tokens", 1)):
        cache, outputs = None, []
        for start in range(0, ids.shape[1], step):
            stop = min(start + step, ids.shape[1])
            out = model(ids[:, start:stop], attention_mask=mask[:, :stop],
                        past_key_values=cache, use_cache=True)
            outputs.append(out["logits"])
            cache = out["past_key_values"]
        result[name] = compare(whole, torch.cat(outputs, dim=1), mask.bool())
        lengths = [v[0].shape[-2] for v in cache.slots.values()]
        if set(lengths) != {ids.shape[1]} or cache.seen_tokens != ids.shape[1]:
            raise AssertionError("CACHE_SEQUENCE_LENGTH")
        result[name]["cache_slots"] = len(lengths)
        result[name]["cache_lengths"] = sorted(set(lengths))
    return result


def objective(model, ids, mask, labels, positions, kind, s_ref):
    out = model(ids, attention_mask=mask, use_cache=False,
                past_key_values=None, prompt_positions=positions)
    ce = shifted_ce_sums(out["logits"], labels)
    loss = ce["sum"] / ce["count"]
    if kind != "CE":
        penalty, count = residual_penalty_sums(out["residuals"], s_ref, kind)
        loss = loss + 0.01 * penalty / count
    return loss


def grad_snapshot(model):
    return {n: (p.grad.detach().cpu().clone() if p.grad is not None else None)
            for n, p in model.named_parameters() if p.requires_grad}


def grad_difference(model, reference):
    diff2, ref2, current2, finite = 0.0, 0.0, 0.0, True
    for name, p in model.named_parameters():
        if not p.requires_grad:
            if p.grad is not None:
                raise AssertionError("FROZEN_PARAMETER_HAS_GRAD")
            continue
        old = reference[name]
        current = p.grad.detach().cpu().float() if p.grad is not None else None
        if current is not None:
            finite = finite and bool(torch.isfinite(current).all())
            current2 += float(current.square().sum())
        if old is not None:
            old = old.float()
            ref2 += float(old.square().sum())
        if old is not None and current is not None:
            diff2 += float((old - current).square().sum())
        elif old is not None:
            diff2 += float(old.square().sum())
        elif current is not None:
            diff2 += float(current.square().sum())
    if not finite or current2 <= 0:
        raise AssertionError("NONFINITE_OR_ZERO_TRAINABLE_GRAD")
    return {"difference_l2": diff2 ** 0.5, "reference_l2": ref2 ** 0.5,
            "current_l2": current2 ** 0.5,
            "relative_l2": (diff2 / ref2) ** 0.5 if ref2 else None,
            "finite": finite}


def scope_check(args, scope):
    started = time.monotonic()
    torch.manual_seed(1401)
    torch.cuda.manual_seed_all(1401)
    torch.cuda.reset_peak_memory_stats()
    model = Phase14LoopModel(load_base(args.model_path), scope=scope)
    ids, mask, labels, positions = synthetic()
    parameters = model.trainable_parameters()
    if len(parameters) != len({id(p) for p in parameters}):
        raise AssertionError("DUPLICATE_OPTIMIZER_PARAMETER")
    original_layer_ids = [id(layer) for layer in model.base.model.layers]
    original_attention_indices = [layer.self_attn.layer_idx for layer in model.base.model.layers]
    result = {"scope": scope, "alignment": alignment(model, ids, mask),
              "trainable_numel": sum(p.numel() for p in parameters),
              "trainable_objects": len(parameters)}
    with torch.no_grad():
        out = model(ids, attention_mask=mask, prompt_positions=positions)
        energies = [float(r.float().square().sum() / r.shape[0])
                    for group in out["residuals"] for r in group]
        s_ref = sum(energies) / len(energies)
    del out
    if not s_ref > 0:
        raise AssertionError("INVALID_SYNTHETIC_SCALE")
    result["synthetic_s_ref_only"] = s_ref
    result["loss_checks"] = {}
    model.train()
    ce_gradients = None
    for kind in ("CE", "SP", "FROB"):
        model.zero_grad(set_to_none=True)
        model.checkpoint_layers = False
        loss = objective(model, ids, mask, labels, positions, kind, s_ref)
        direct_loss = float(loss.detach())
        loss.backward()
        gradients = grad_snapshot(model)
        if kind == "CE":
            ce_gradients = gradients
        effect = grad_difference(model, ce_gradients)
        model.zero_grad(set_to_none=True)
        model.checkpoint_layers = True
        loss = objective(model, ids, mask, labels, positions, kind, s_ref)
        checkpoint_loss = float(loss.detach())
        loss.backward()
        agreement = grad_difference(model, gradients)
        if abs(direct_loss - checkpoint_loss) > (TOLERANCES["checkpoint_loss_atol"] +
                                                abs(direct_loss) * TOLERANCES["checkpoint_loss_rtol"]):
            raise AssertionError("CHECKPOINT_LOSS_DIFFERENCE")
        if agreement["difference_l2"] > (TOLERANCES["checkpoint_gradient_absolute_l2"] +
                                        TOLERANCES["checkpoint_gradient_relative_l2"] * agreement["reference_l2"]):
            raise AssertionError(f"CHECKPOINT_GRADIENT_DIFFERENCE {agreement}")
        if kind != "CE" and effect["difference_l2"] <= 0:
            raise AssertionError("REGULARIZER_DID_NOT_CHANGE_GRADIENT")
        result["loss_checks"][kind] = {"direct_loss": direct_loss,
                                      "checkpoint_loss": checkpoint_loss,
                                      "checkpoint_gradients": agreement,
                                      "effect_relative_to_ce": effect}
        if kind != "CE":
            del gradients
    del ce_gradients
    frozen_versions = {n: p._version for n, p in model.named_parameters() if not p.requires_grad}
    # Representative prefix, window, suffix, embedding and final norm updates.
    probes = {}
    for name, p in model.named_parameters():
        if p.requires_grad and ("lora_B" in name or any(key in name for key in (
                "layers.0.", "layers.15.", "layers.19.", "embed_tokens", "model.norm"))):
            probes[name] = p.detach().flatten()[:1024].cpu().clone()
    optimizer = torch.optim.AdamW(parameters, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    optimizer.step()
    del optimizer
    changes = {n: float((p.detach().flatten()[:1024].cpu().float() - probes[n].float()).norm())
               for n, p in model.named_parameters() if n in probes}
    if not any(v > 0 for v in changes.values()):
        raise AssertionError("NO_TRAINABLE_PARAMETER_UPDATED")
    if scope == "FULL" and not any(v > 0 for n, v in changes.items() if "layers.0." in n or "layers.19." in n):
        raise AssertionError("FULL_OUTSIDE_WINDOW_NOT_UPDATED")
    for n, p in model.named_parameters():
        if n in frozen_versions and p._version != frozen_versions[n]:
            raise AssertionError("FROZEN_PARAMETER_CHANGED")
    if original_layer_ids != [id(x) for x in model.base.model.layers]:
        raise AssertionError("LAYER_OWNERSHIP_CHANGED")
    if original_attention_indices != [x.self_attn.layer_idx for x in model.base.model.layers]:
        raise AssertionError("ATTENTION_LAYER_INDEX_MUTATED")
    result["representative_update_l2"] = changes
    result["frozen_parameters_unchanged"] = True
    result["shared_layer_objects_unchanged"] = True
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        reference = model(ids, attention_mask=mask)["logits"].cpu()
    checkpoint_path = Path(args.output) / scope / "checkpoint"
    model.save_checkpoint(checkpoint_path, {"purpose": "synthetic_engineering_only"})
    torch.save(reference, checkpoint_path.parent / "synthetic_reference.pt")
    write_json(checkpoint_path.parent / "parameters.json", model.parameter_manifest())
    result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    result["elapsed_before_reload_seconds"] = time.monotonic() - started
    return result


def reload_check(args):
    checkpoint_path = Path(args.reload)
    config = json.loads((checkpoint_path / "config.json").read_text())
    model = Phase14LoopModel(load_base(args.model_path), scope=config["scope"])
    model.load_checkpoint(checkpoint_path)
    model.eval()
    ids, mask, _, _ = synthetic()
    with torch.no_grad():
        actual = model(ids, attention_mask=mask)["logits"]
    reference = torch.load(checkpoint_path.parent / "synthetic_reference.pt", weights_only=True).cuda()
    result = compare(reference, actual, mask.bool())
    result["pid"] = os.getpid()
    result["fresh_process"] = True
    write_json(checkpoint_path.parent / "reload.json", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--scopes", nargs="+", default=["LORA", "WINDOW", "FULL"], choices=["LORA", "WINDOW", "FULL"])
    parser.add_argument("--reload")
    args = parser.parse_args()
    if args.reload:
        reload_check(args)
        return
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "tolerances.json", TOLERANCES)
    result = {"torch": torch.__version__, "transformers": transformers.__version__,
              "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
              "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
              "pid": os.getpid(), "scopes": []}
    write_json(output / "environment.json", result)
    try:
        for scope in args.scopes:
            (output / scope).mkdir()
            write_json(output / "progress.json", {"stage": "scope_preflight", "scope": scope})
            scope_result = scope_check(args, scope)
            gc.collect()
            torch.cuda.empty_cache()
            command = [sys.executable, __file__, "--model-path", args.model_path,
                       "--output", args.output, "--reload", str(output / scope / "checkpoint")]
            subprocess.run(command, check=True, timeout=600)
            scope_result["reload"] = json.loads((output / scope / "reload.json").read_text())
            if scope_result["reload"]["pid"] == os.getpid():
                raise AssertionError("RELOAD_NOT_NEW_PROCESS")
            result["scopes"].append(scope_result)
            write_json(output / "summary.json", result)
        write_json(output / "complete.json", {"exit_code": 0, "scopes": args.scopes})
    except Exception as exc:
        write_json(output / "failure.json", {"error_type": type(exc).__name__, "message": str(exc)})
        raise


if __name__ == "__main__":
    main()
