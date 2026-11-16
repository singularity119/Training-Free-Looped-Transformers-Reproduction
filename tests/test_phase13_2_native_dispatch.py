"""Check fused interface validation neither patches functions nor hides mismatch."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest


def load():
    spec = importlib.util.spec_from_file_location("preflight", Path(__file__).resolve().parents[1] / "scripts/loopscope/phase13_2/preflight.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def conv(x, weight, bias, activation, seq_idx): pass
def update(x, state, weight, bias, activation): pass
def delta(q, k, v, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel): pass
def norm(size, eps, activation, device, dtype): pass


def test_preserves_vendor_dispatch_and_binds_exact_interfaces():
    impl = SimpleNamespace(causal_conv1d_fn=conv, causal_conv1d_update=update,
        chunk_gated_delta_rule=delta, fused_recurrent_gated_delta_rule=delta,
        FusedRMSNormGated=norm, is_fast_path_available=True)
    before = vars(impl).copy()
    assert load().inspect_vendor_kernels(impl)["interfaces_bound"]
    assert vars(impl) == before
    impl.chunk_gated_delta_rule = update
    with pytest.raises(TypeError):
        load().inspect_vendor_kernels(impl)


def test_loading_info_sets_preserve_diagnostics(tmp_path):
    import json
    p = tmp_path / "loading_info.json"
    load().write_json(p, {"missing_keys": set(), "unexpected_keys": {"mtp.b", "mtp.a"}})
    assert json.loads(p.read_text()) == {"missing_keys": [], "unexpected_keys": ["mtp.a", "mtp.b"]}
    invalid = tmp_path / "invalid.json"
    with pytest.raises(TypeError):
        load().write_json(invalid, {"value": object()})
    assert not invalid.exists()
