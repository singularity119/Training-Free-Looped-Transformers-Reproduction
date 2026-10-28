"""No CUDA work: prepared allocator controls tested with an explicit fake API."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from tflt.loopscope.phase12_followup_packing import (
    ALLOCATOR_CONFIG, configure_allocator, load_plan, prepare_environment,
    prepared_plan, validate_plan,
)


def fake_torch(*, readback=True, backend="native", memory=102085492736):
    events = []
    cuda = types.SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 1,
        get_device_properties=lambda device: types.SimpleNamespace(total_memory=memory),
        get_allocator_backend=lambda: backend,
        set_per_process_memory_fraction=lambda fraction, device: events.append((fraction, device)))
    if readback:
        cuda.get_per_process_memory_fraction = lambda device: .35
    return types.SimpleNamespace(cuda=cuda), events


class PackingTests(unittest.TestCase):
    def test_plan_is_preparation_only_and_population_independent(self):
        baseline = {"peak_allocated_bytes": 13583328768, "peak_reserved_bytes": 44358959104,
                    "source_uri": "readable-evidence-reference"}
        plan = prepared_plan(baseline)
        self.assertIs(validate_plan(plan), plan)
        self.assertEqual(plan["baseline_measurements"], baseline)
        self.assertFalse(plan["submission_authorized"])
        self.assertEqual(plan["status"], "PREPARED_UNMEASURED")
        self.assertEqual(plan["whole_card_headroom_status"], "UNMEASURED")
        self.assertEqual(plan["total_allocator_fraction"], .7)
        self.assertEqual(plan["packing"] * plan["per_process_memory_fraction"], .7)
        self.assertNotIn("expected_records", plan)

    def test_no_silent_resource_or_authority_amendments(self):
        for field, value in (("packing", 3), ("total_cards", 16),
                             ("per_process_memory_fraction", .5),
                             ("total_allocator_fraction", .9),
                             ("minimum_whole_card_headroom_fraction", .1),
                             ("submission_authorized", True),
                             ("speedup", "2x"), ("whole_card_headroom_status", "PASSED"),
                             ("allocator_settings_verification", "VERIFIED"),
                             ("allocator_config", "backend:cudaMallocAsync")):
            with self.subTest(field=field):
                plan = prepared_plan()
                plan[field] = value
                with self.assertRaises(ValueError):
                    validate_plan(plan)

    def test_plan_readback_and_explicit_child_environment(self):
        plan = prepared_plan()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "packing.json"
            path.write_text(json.dumps(plan))
            self.assertEqual(load_plan(path), plan)
        child = {"CUDA_VISIBLE_DEVICES": "GPU-example", "PYTORCH_CUDA_ALLOC_CONF": "previous-request"}
        evidence = prepare_environment(plan, environ=child)
        self.assertEqual(child["PYTORCH_CUDA_ALLOC_CONF"], ALLOCATOR_CONFIG)
        self.assertEqual(child["CUDA_VISIBLE_DEVICES"], "GPU-example")
        self.assertEqual(evidence["allocator_config_previous"], "previous-request")
        self.assertEqual(evidence["expandable_segments_effective_status"], "REQUESTED_UNVERIFIED")

    def test_actual_native_fraction_applied_without_claiming_device_safety(self):
        torch, events = fake_torch()
        with patch.dict(os.environ, {"PYTORCH_CUDA_ALLOC_CONF": ALLOCATOR_CONFIG}):
            evidence = configure_allocator(torch, prepared_plan())
        self.assertEqual(events, [(.35, 0)])
        self.assertEqual(evidence["per_process_memory_fraction_readback"], .35)
        self.assertEqual(evidence["per_process_allocator_limit_bytes"], int(102085492736 * .35))
        self.assertFalse(evidence["non_pytorch_cuda_memory_included_in_cap"])
        self.assertEqual(evidence["whole_card_headroom_status"], "UNMEASURED")
        self.assertEqual(evidence["expandable_segments_effective_status"], "REQUESTED_UNVERIFIED")

    def test_unavailable_public_readback_is_reported_without_inventing_a_value(self):
        torch, events = fake_torch(readback=False)
        with patch.dict(os.environ, {"PYTORCH_CUDA_ALLOC_CONF": ALLOCATOR_CONFIG}):
            evidence = configure_allocator(torch, prepared_plan())
        self.assertEqual(events, [(.35, 0)])
        self.assertIsNone(evidence["per_process_memory_fraction_readback"])
        self.assertEqual(evidence["fraction_readback_status"], "PUBLIC_API_UNAVAILABLE")

    def test_no_unbounded_allocator_or_wrong_device_fallback(self):
        for torch in (fake_torch(backend="cudaMallocAsync")[0], fake_torch(memory=141 * 2**30)[0]):
            with patch.dict(os.environ, {"PYTORCH_CUDA_ALLOC_CONF": ALLOCATOR_CONFIG}):
                with self.assertRaises(ValueError):
                    configure_allocator(torch, prepared_plan())
        torch, events = fake_torch()
        torch.cuda.get_per_process_memory_fraction = lambda device: .5
        with patch.dict(os.environ, {"PYTORCH_CUDA_ALLOC_CONF": ALLOCATOR_CONFIG}):
            with self.assertRaises(ValueError):
                configure_allocator(torch, prepared_plan())
        self.assertEqual(events, [(.35, 0)])

    def test_worker_early_bootstrap_sets_environment_without_package_import(self):
        scripts = Path(__file__).resolve().parents[1] / "scripts/loopscope"
        sys.path.insert(0, str(scripts))
        spec = importlib.util.spec_from_file_location("packing_worker_for_test", scripts / "phase12_followup_worker.py")
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "packing.json"
            path.write_text(json.dumps(prepared_plan()))
            modules_without_torch = {key: value for key, value in sys.modules.items()
                                     if key != "torch" and not key.startswith("torch.")}
            with patch.dict(sys.modules, modules_without_torch, clear=True), patch.dict(os.environ, {}, clear=True):
                self.assertEqual(worker.bootstrap_packing_environment(["--packing-plan", str(path)])["packing"], 2)
                self.assertEqual(os.environ["PYTORCH_CUDA_ALLOC_CONF"], ALLOCATOR_CONFIG)
            with patch.dict(sys.modules, {"torch": object()}):
                with self.assertRaises(ValueError):
                    worker.bootstrap_packing_environment(["--packing-plan", str(path)])


if __name__ == "__main__":
    unittest.main()
