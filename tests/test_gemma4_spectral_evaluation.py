"""Targeted Gemma spectral lifecycle, stash and frozen-bank CPU checks."""
import json
from pathlib import Path

import pytest

from tflt.loopscope.gemma4_extension.spectral_evaluation import (
    GemmaSpectralWindowAdapter, make_runtime, generation_forward_context,
)
from tflt.loopscope.phase13_2.evaluation_contract import GROUPS, LEGACY


def cells():
    groups = json.loads((Path(__file__).parents[1] / LEGACY).read_text())["groups"]
    assert tuple(c["group_id"] for c in groups) == GROUPS
    return groups


def test_virtual_euler_and_native_stash():
    """No tensor dependencies: callbacks never transform the committed stash."""
    class Snapshot:
        restores = 0
        def restore(self):
            self.restores += 1
    adapter = object.__new__(GemmaSpectralWindowAdapter)
    adapter.start, adapter.end, adapter.k, adapter.step = 17, 21, 3, 1 / 3
    adapter.replaying = False
    snapshot = Snapshot()
    adapter.active = {"input": 1., "routes": dict.fromkeys(range(17, 21)), "snapshot": snapshot}
    passes, callbacks = [], []
    def run(x):
        passes.append(x)
        return 2 * x
    def callback(delta, t):
        callbacks.append(t)
        return .5 * delta
    adapter._run, adapter.runtime = run, callback
    assert adapter._after(None, (), {}, 2.) == pytest.approx((1 + 1 / 6) ** 3)
    assert callbacks == [0, 1, 2]
    assert len(passes) == 3 and passes[-1] == 1.
    assert snapshot.restores == 3
    assert adapter.last_counts == {"virtual_passes": 3, "stash_passes": 1}
    assert adapter.active is None and not adapter.replaying


@pytest.fixture(scope="module")
def tiny_gemma():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if transformers.__version__ != "5.11.0":
        pytest.skip("requires isolated Gemma Transformers 5.11.0")
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig
    torch.manual_seed(1911)
    config = Gemma4TextConfig(vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=24, num_attention_heads=2, num_key_value_heads=2,
        head_dim=8, global_head_dim=16, sliding_window=4,
        max_position_embeddings=256, final_logit_softcapping=30.,
        layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 4,
        num_kv_shared_layers=6, vocab_size_per_layer_input=64,
        hidden_size_per_layer_input=4)
    config._attn_implementation = "eager"
    return Gemma4ForCausalLM(config).eval()


@pytest.mark.parametrize("cell", cells(), ids=lambda c: c["group_id"])
def test_all18_prefill_decode_and_question_isolation(tiny_gemma, cell):
    import torch
    from contextlib import nullcontext
    model = tiny_gemma
    ids = torch.tensor([[3, 4, 5, 6, 7, 8]])
    runtime = make_runtime(cell)
    adapter = (None if cell["policy"] == "native" else
               GemmaSpectralWindowAdapter(model, 17, cell, runtime))
    with torch.no_grad():
        native = model(input_ids=ids, use_cache=True, return_shared_kv_states=True)
        original_forward = model.forward
        results = []
        for question in range(2):
            with adapter if adapter is not None else nullcontext():
                with generation_forward_context(model, runtime, str(question), ids[0].tolist(),
                                                special_ids=[3, 8]) as report:
                    result = model(input_ids=ids, use_cache=True, return_shared_kv_states=True)
                    # The window's producer cache is the native x0 stash.
                    for i in range(17, min(21, len(native.past_key_values.layers))):
                        for field in ("keys", "values"):
                            torch.testing.assert_close(getattr(result.past_key_values.layers[i], field),
                                getattr(native.past_key_values.layers[i], field), rtol=0, atol=0)
                    # Consumers after layer 20 see the native committed shared
                    # producers, not a residual-transformed virtual pass.
                    for key, pair in native.shared_kv_states.items():
                        for a, b in zip(pair, result.shared_kv_states[key]):
                            torch.testing.assert_close(a, b, rtol=0, atol=0)
                    prefill = result.logits.clone()
                    for token in (9, 10):
                        result = model(input_ids=ids.new_tensor([[token]]), use_cache=True,
                                       past_key_values=result.past_key_values)
                    results.append((prefill, result.logits.clone()))
                assert report["prefill_count"] == 1 and report["decode_count"] == 2
                assert [f["cache_length_after"] for f in report["forwards"]] == [6, 7, 8]
                if adapter is not None:
                    assert adapter.last_counts == {"virtual_passes": cell["k"], "stash_passes": 1}
            assert model.forward == original_forward
            if adapter is not None:
                assert not adapter.handles and adapter.active is None
            if runtime is not None:
                summary = runtime.summary()
                assert summary["bank_released"] and summary["decode_refits"] == 0
        for a, b in zip(*results):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(model(input_ids=ids, use_cache=True).logits,
                                   native.logits, rtol=0, atol=0)


def test_k1_native_identity(tiny_gemma):
    import torch
    model = tiny_gemma
    ids = torch.tensor([[3, 4, 5, 6, 7, 8]])
    with torch.no_grad():
        native = model(input_ids=ids, use_cache=True)
        with GemmaSpectralWindowAdapter(model, 17, {"policy": "loop", "k": 1}) as adapter:
            actual = model(input_ids=ids, use_cache=True)
            torch.testing.assert_close(actual.logits, native.logits, rtol=0, atol=0)
            for token in (9, 10):
                adapter.replaying = True
                native = model(input_ids=ids.new_tensor([[token]]), use_cache=True,
                               past_key_values=native.past_key_values)
                adapter.replaying = False
                actual = model(input_ids=ids.new_tensor([[token]]), use_cache=True,
                               past_key_values=actual.past_key_values)
                torch.testing.assert_close(actual.logits, native.logits, rtol=0, atol=0)


def test_callback_exception_rolls_back_real_cache(tiny_gemma):
    import torch
    from transformers.cache_utils import DynamicCache
    from collections import UserDict
    model = tiny_gemma
    cache, shared = DynamicCache(config=model.config), UserDict()
    # Outside-window cache updates are native; only affected window state is
    # owned by this transaction and must roll back when a callback fails.
    class Fail:
        k = 2
        def __call__(self, delta, t):
            raise RuntimeError("spectral callback failed")
    with torch.no_grad(), pytest.raises(RuntimeError, match="spectral callback failed"):
        with GemmaSpectralWindowAdapter(model, 17, {"policy": "current_t", "k": 2}, Fail()) as adapter:
            model(input_ids=torch.tensor([[3, 4, 5, 6, 7, 8]]), use_cache=True,
                  past_key_values=cache, shared_kv_states=shared)
    assert not adapter.handles and adapter.active is None
    assert not cache.layers[17].is_initialized
