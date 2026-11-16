import importlib.util
from pathlib import Path


def test_vendor_fused_presence_still_constructs_native_layer():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as impl
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    spec = importlib.util.spec_from_file_location("preflight", Path(__file__).resolve().parents[1] / "scripts/loopscope/phase13_2/preflight.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names = ("causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule", "FusedRMSNormGated", "is_fast_path_available")
    saved = {n: getattr(impl, n) for n in names}
    def forbidden(*args, **kwargs):
        raise AssertionError("vendor fused path selected")
    try:
        for n in names[:-1]:
            setattr(impl, n, forbidden)
        impl.is_fast_path_available = True
        assert all(module.select_native_linear_kernels(impl).values())
        layer = impl.Qwen3_5GatedDeltaNet(Qwen3_5TextConfig(hidden_size=32, linear_num_value_heads=2, linear_num_key_heads=2, linear_key_head_dim=8, linear_value_head_dim=8), layer_idx=0)
        assert isinstance(layer.norm, impl.Qwen3_5RMSNormGated)
        assert layer.causal_conv1d_fn is None
        assert layer.causal_conv1d_update is impl.torch_causal_conv1d_update
        assert layer.chunk_gated_delta_rule is impl.torch_chunk_gated_delta_rule
        assert layer.recurrent_gated_delta_rule is impl.torch_recurrent_gated_delta_rule
    finally:
        for n, value in saved.items():
            setattr(impl, n, value)
