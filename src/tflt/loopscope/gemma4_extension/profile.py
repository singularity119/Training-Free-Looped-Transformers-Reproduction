"""Pinned Gemma 4 text profiles and outcome-blind width-four candidates.

Native-scoreable candidates do not imply a verified loop implementation. This
module records dependency facts; it does not select windows or run bootstrap.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

TRANSFORMERS_VERSION = "5.11.0"
MODEL_BINDINGS = {
    "gemma-4-E4B-it": {
        "model_type": "gemma4", "text_model_type": "gemma4_text", "num_hidden_layers": 42,
        "hidden_size": 2560, "hidden_size_per_layer_input": 256, "num_kv_shared_layers": 18,
        "sliding_window": 512, "boundary_interval": [13, 29],
        "loader_class": "Gemma4ForConditionalGeneration", "causal_class": "Gemma4ForCausalLM",
        "source_revision": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
    },
    "gemma-4-12B-it": {
        "model_type": "gemma4_unified", "text_model_type": "gemma4_unified_text", "num_hidden_layers": 48,
        "hidden_size": 3840, "hidden_size_per_layer_input": 0, "num_kv_shared_layers": 0,
        "sliding_window": 1024, "boundary_interval": [15, 33],
        "loader_class": "Gemma4UnifiedForConditionalGeneration", "causal_class": "Gemma4UnifiedForCausalLM",
        "source_revision": "43c9d014b231474fa7212dbb48a762566c2b255d",
    },
}


def mapped_boundary(boundary, depth):
    """Exact nearest-integer, half-up scaling from the old 32-layer domain."""
    return (2 * boundary * depth + 32) // 64


def layer_dependencies(text_config):
    """Mirror pinned attention ownership, without constructing model tensors."""
    depth = text_config["num_hidden_layers"]
    types = text_config["layer_types"]
    shared_count = text_config["num_kv_shared_layers"]
    first_shared = depth - shared_count
    producers = {kind: max(i for i in range(first_shared) if types[i] == kind) for kind in set(types)}
    rows = []
    for i, kind in enumerate(types):
        shared = i >= first_shared
        source = producers[kind] if shared else i
        alternative = bool(text_config.get("attention_k_eq_v")) and kind == "full_attention"
        rows.append({
            "layer": i, "attention_type": kind, "mask_key": kind, "rotary_key": kind,
            "per_layer_input_index": i if text_config["hidden_size_per_layer_input"] else None,
            "kv_source_layer": source, "shared_kv_consumer": shared,
            "shared_kv_key": kind if shared or i == producers[kind] else None,
            "writes_shared_forward_state": i == producers[kind],
            "updates_cross_token_cache": not shared,
            "kv_heads": text_config["num_global_key_value_heads"] if alternative else text_config["num_key_value_heads"],
            "head_dim": (text_config.get("global_head_dim") or text_config["head_dim"])
                if kind == "full_attention" else text_config["head_dim"],
            "key_equals_value_projection": alternative,
            # 5.11.0 DynamicCache slices [:-num_kv_shared_layers] even for zero.
            "native_dynamic_cache_class": None if shared else
                ("DynamicSlidingWindowLayer" if shared_count and kind == "sliding_attention" else "DynamicLayer"),
        })
    return rows


def bind_profile(config, model_name, transformers_version=TRANSFORMERS_VERSION):
    if transformers_version != TRANSFORMERS_VERSION:
        raise ValueError("Gemma4 extension requires pinned transformers==5.11.0")
    binding = MODEL_BINDINGS[model_name]
    config = config.to_dict() if hasattr(config, "to_dict") else config
    text = config.get("text_config", config)
    expected_type = binding["model_type"] if "text_config" in config else binding["text_model_type"]
    if config["model_type"] != expected_type or text["model_type"] != binding["text_model_type"]:
        raise ValueError("model family differs from frozen checkpoint")
    for field in ("num_hidden_layers", "hidden_size", "hidden_size_per_layer_input",
                  "num_kv_shared_layers", "sliding_window"):
        if text[field] != binding[field]:
            raise ValueError(f"frozen {model_name} {field} differs")
    depth = text["num_hidden_layers"]
    if text["layer_types"] != ["full_attention" if i % 6 == 5 else "sliding_attention" for i in range(depth)]:
        raise ValueError("frozen five-sliding/one-full layer sequence differs")
    if text.get("final_logit_softcapping") != 30.0:
        raise ValueError("frozen final logit softcap differs")
    boundaries = [mapped_boundary(b, depth) for b in (10, 22)]
    if boundaries != binding["boundary_interval"]:
        raise ValueError("candidate depth mapping differs from control")
    return {
        "schema": "loopscope.gemma4_extension.profile.v1", "model_name": model_name,
        "transformers_version": transformers_version, "checkpoint_binding": dict(binding),
        "boundary_count": depth + 1, "boundary_interval": boundaries, "window_width": 4,
        "attention_backend": "eager", "native_eager_text_mask_supported": True,
        "mask_route": {"full_attention": "create_causal_mask", "sliding_attention": "create_sliding_window_causal_mask"},
        "text_decoder_path": "model.language_model", "causal_decoder_path": "model",
        "norm_path": "decoder.norm", "head_path": "lm_head",
        "raw_boundary_path": "embedding output and decoder-layer outputs before decoder.norm",
        "logit_projection": "lm_head(norm(raw_boundary)); tanh(logits/30)*30 in native dtype",
        "per_layer_input_route": "second positional decoder argument, reused per physical layer"
            if text["hidden_size_per_layer_input"] else None,
        "shared_forward_state": "UserDict[str, tuple[key_tensor,value_tensor]] passed as shared_kv_states",
        "shared_state_lifetime": "current native forward; distinct from cross-token Cache.layers",
        "native_cache_zero_shared_caveat": text["num_kv_shared_layers"] == 0,
        "native_cache_zero_shared_detail": "5.11.0 [:-0] empties configured layer types; lazy DynamicLayer retains full KV"
            if text["num_kv_shared_layers"] == 0 else None,
        "layers": layer_dependencies(text),
        "evidence_boundary": "source/config binding; real weights, GPU dispatch and loop correctness require Gate B",
    }


def candidate_manifest(profile):
    low, high = profile["boundary_interval"]
    layers = profile["layers"]
    candidates = []
    for start in range(low, high - 3):
        end = start + 4
        inside = set(range(start, end))
        selected = layers[start:end]
        incoming = [{"consumer": r["layer"], "producer": r["kv_source_layer"], "type": r["attention_type"]}
                    for r in selected if r["shared_kv_consumer"] and r["kv_source_layer"] not in inside]
        outgoing = [{"producer": r["kv_source_layer"], "consumer": r["layer"], "type": r["attention_type"]}
                    for r in layers if r["shared_kv_consumer"] and r["kv_source_layer"] in inside and r["layer"] not in inside]
        candidates.append({"start": start, "end": end, "entry_boundary": start, "exit_boundary": end,
            "layers": [dict(r) for r in selected], "attention_composition": dict(Counter(r["attention_type"] for r in selected)),
            "incoming_shared_dependencies": incoming, "outgoing_shared_dependencies": outgoing,
            "native_scoreable": True, "loop_verified": False, "loop_verification_evidence": None,
            "loop_status": "NOT_VERIFIED_GATE_B_REQUIRED"})
    return {"schema": "loopscope.gemma4_extension.candidates.v1", "model_name": profile["model_name"],
            "boundary_interval": [low, high], "width": 4, "candidate_count": len(candidates),
            "candidate_order": "start ascending", "candidates": candidates}


def resolve_text_modules(model):
    import transformers
    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise RuntimeError("requires transformers==5.11.0")
    name = type(model).__name__
    if name in {b["loader_class"] for b in MODEL_BINDINGS.values()}:
        decoder = model.model.language_model
    elif name in {b["causal_class"] for b in MODEL_BINDINGS.values()}:
        decoder = model.model
    else:
        raise TypeError("unsupported Gemma4 model class: " + name)
    return decoder, decoder.layers, decoder.norm, model.lm_head


def verify_reused_calibration(path):
    """Read only the frozen input manifest; preserve its order and all prompts."""
    path = Path(path)
    rows = [json.loads(line) for line in path.read_text().split("\n") if line.strip()]
    expected = {"mmlu_pro": 70, "logiqa2": 256, "gpqa_main": 20, "bbh": 20}
    if len(rows) != 366 or dict(Counter(r["benchmark"] for r in rows)) != expected:
        raise ValueError("requires the frozen four-benchmark 366-row manifest")
    identities = [r["identity"] for r in rows]
    if len(set(identities)) != 366:
        raise ValueError("duplicate frozen calibration identities")
    forbidden = {"gold", "gold_letter", "target", "correct", "score", "input_ids", "prompt", "answer", "cot_content"}
    if any(forbidden.intersection(r) or not r.get("user_message") for r in rows):
        raise ValueError("calibration contains labels/old-tokenizer fields or lacks task text")
    return {"source_path": str(path.resolve()), "count": 366, "benchmark_counts": expected,
            "ordered_identities": identities, "sampling": "none: original manifest/order reused",
            "prompt_policy": "original user_message unchanged; each Gemma native template retokenizes",
            "target_gold_in_records": False, "predictions_read": False}
