import json
from pathlib import Path

import pytest

from tflt.loopscope.gemma4_extension.profile import (
    MODEL_BINDINGS, bind_profile, candidate_manifest, layer_dependencies,
    mapped_boundary, verify_reused_calibration,
)


def frozen_config(name):
    b = MODEL_BINDINGS[name]
    t = {k: b[k] for k in ("num_hidden_layers", "hidden_size", "hidden_size_per_layer_input",
                            "num_kv_shared_layers", "sliding_window")}
    t.update(model_type=b["text_model_type"], layer_types=["full_attention" if i % 6 == 5
        else "sliding_attention" for i in range(b["num_hidden_layers"])],
        final_logit_softcapping=30., head_dim=256, global_head_dim=512,
        num_key_value_heads=2 if name == "gemma-4-E4B-it" else 8,
        num_global_key_value_heads=None if name == "gemma-4-E4B-it" else 1,
        attention_k_eq_v=name == "gemma-4-12B-it")
    return {"model_type": b["model_type"], "text_config": t}


@pytest.mark.parametrize("name,interval,count", [
    ("gemma-4-E4B-it", [13, 29], 13), ("gemma-4-12B-it", [15, 33], 15)])
def test_frozen_domain_and_scoreability_are_separate_from_loop_validation(name, interval, count):
    manifest = candidate_manifest(bind_profile(frozen_config(name), name))
    assert manifest["boundary_interval"] == interval
    assert manifest["candidate_count"] == count
    assert [r["start"] for r in manifest["candidates"]] == list(range(interval[0], interval[1] - 3))
    assert all(r["native_scoreable"] and not r["loop_verified"] for r in manifest["candidates"])
    assert mapped_boundary(1, 48) == 2  # 1.5 rounds up, unlike bankers' rounding.


def test_e4b_shared_dependencies_cross_both_sides_of_window():
    profile = bind_profile(frozen_config("gemma-4-E4B-it"), "gemma-4-E4B-it")
    layers = profile["layers"]
    assert [r["layer"] for r in layers if r["writes_shared_forward_state"]] == [22, 23]
    assert layers[24]["kv_source_layer"] == 22
    assert layers[29]["kv_source_layer"] == 23
    assert all(not r["updates_cross_token_cache"] for r in layers[24:])
    windows = {r["start"]: r for r in candidate_manifest(profile)["candidates"]}
    assert windows[19]["outgoing_shared_dependencies"]
    assert windows[23]["incoming_shared_dependencies"] == [
        {"consumer": i, "producer": 22, "type": "sliding_attention"} for i in (24, 25, 26)]
    assert all(r["per_layer_input_index"] == r["layer"] for r in layers)


def test_unified_head_shapes_and_actual_native_cache_caveat():
    profile = bind_profile(frozen_config("gemma-4-12B-it"), "gemma-4-12B-it")
    assert profile["native_cache_zero_shared_caveat"]
    layers = profile["layers"]
    assert (layers[0]["kv_heads"], layers[0]["head_dim"]) == (8, 256)
    assert (layers[5]["kv_heads"], layers[5]["head_dim"]) == (1, 512)
    assert all(r["native_dynamic_cache_class"] == "DynamicLayer" for r in layers)
    assert not any(r["shared_kv_consumer"] for r in layers)
    cfg = frozen_config("gemma-4-12B-it")
    cfg["text_config"]["num_hidden_layers"] = 47
    with pytest.raises(ValueError, match="num_hidden_layers"):
        bind_profile(cfg, "gemma-4-12B-it")


def test_reused_manifest_preserves_original_order_and_native_unicode(tmp_path):
    rows = []
    for name, count in [("mmlu_pro", 70), ("logiqa2", 256), ("gpqa_main", 20), ("bbh", 20)]:
        rows.extend({"identity": f"{name}/{i}", "benchmark": name,
                     "user_message": "Question\u2028text"} for i in range(count))
    rows.reverse()
    path = tmp_path / "calibration.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    report = verify_reused_calibration(path)
    assert report["ordered_identities"] == [r["identity"] for r in rows]
    assert report["sampling"].startswith("none")


def test_pinned_native_attention_cache_and_eager_masks():
    transformers = pytest.importorskip("transformers")
    if transformers.__version__ != "5.11.0":
        pytest.skip("requires the separate pinned Gemma4 environment")
    import torch
    from transformers import Gemma4TextConfig, Gemma4UnifiedTextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextAttention
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedTextAttention
    from transformers.cache_utils import DynamicCache
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    for name, cls, attention in [("gemma-4-E4B-it", Gemma4TextConfig, Gemma4TextAttention),
                                ("gemma-4-12B-it", Gemma4UnifiedTextConfig, Gemma4UnifiedTextAttention)]:
        values = frozen_config(name)["text_config"]
        values.update(hidden_size=16, num_attention_heads=2, num_key_value_heads=1,
                      num_global_key_value_heads=1, head_dim=4, global_head_dim=4,
                      hidden_size_per_layer_input=4 if name == "gemma-4-E4B-it" else 0,
                      sliding_window=4, intermediate_size=24, vocab_size=32,
                      vocab_size_per_layer_input=32)
        config = cls(**values)
        config._attn_implementation = "eager"
        expected = layer_dependencies(config.to_dict())
        for row in expected:
            native = attention(config, row["layer"])
            assert native.is_kv_shared_layer == row["shared_kv_consumer"]
            assert native.store_full_length_kv == row["writes_shared_forward_state"]
        cache = DynamicCache(config=config)
        if name == "gemma-4-E4B-it":
            assert len(cache.layers) == 24
            assert type(cache.layers[0]).__name__ == "DynamicSlidingWindowLayer"
        else:
            assert len(cache.layers) == 0
            cache.update(torch.zeros(1, 1, 6, 4), torch.zeros(1, 1, 6, 4), 0)
            assert type(cache.layers[0]).__name__ == "DynamicLayer"
            assert cache.layers[0].keys.shape[-2] == 6  # Native retains >4 sliding length.
        args = dict(config=config, inputs_embeds=torch.zeros(1, 8, 16),
                    attention_mask=torch.ones(1, 8), past_key_values=None,
                    position_ids=torch.arange(8)[None, :])
        full, sliding = create_causal_mask(**args), create_sliding_window_causal_mask(**args)
        assert full.shape == sliding.shape == (1, 1, 8, 8)
        assert full[0, 0, 7, 0] == 0 and sliding[0, 0, 7, 0] < 0
        assert sliding[0, 0, 7, 4] == 0 and full[0, 0, 0, 1] < 0
