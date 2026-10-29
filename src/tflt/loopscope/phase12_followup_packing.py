"""Prepared independent-worker allocator request; neither a GPU test nor submission GO.

These controls change process placement and allocator reservations only. They
do not choose a population, model, sampling rule, seed, output cap or dtype.
Whole-device memory also includes allocations outside PyTorch's allocator.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

SCHEMA = "loopscope.phase12.followup.packing.v1"
ALLOCATOR_CONFIG = "backend:native,expandable_segments:True"
PROCESS_MEMORY_FRACTION = 0.35


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepared_plan(baseline_measurements=None, *, gpu_family="H20", total_cards=8, packing=None):
    """Describe the user's prepare-only request without implying measured safety."""
    result = {"schema": SCHEMA, "status": "PREPARED_UNMEASURED",
        "authority": "direct_user_prepare_only_20261029", "submission_authorized": False,
        "packing": 2, "total_cards": 8,
        "per_process_memory_fraction": PROCESS_MEMORY_FRACTION,
        "total_allocator_fraction": 0.70,
        "minimum_whole_card_headroom_fraction": 0.20,
        "allocator_config": ALLOCATOR_CONFIG,
        "allocator_settings_verification": "REQUESTED_UNVERIFIED",
        "speedup": "UNMEASURED",
        "whole_card_headroom_status": "UNMEASURED",
        "limitation": "Allocator caps exclude non-PyTorch CUDA/context memory;"
                      "requested expandable segments and speedup are not GPU-validated."}
    require((gpu_family, total_cards) in (("H20", 8), ("A100", 16), ("A100", 6)),
            "unsupported prepared accelerator/card profile")
    if gpu_family == "A100":
        result.update(gpu_family="A100", total_cards=total_cards, local_cards=1 if total_cards == 6 else 8, packing=3,
                      per_process_memory_fraction=.23, total_allocator_fraction=.69,
                      memory_capacity_gib_range=[75, 85])
    require(packing is None or packing == result["packing"],
            "requested packing differs from the authorized accelerator profile")
    if baseline_measurements is not None:
        result["baseline_measurements"] = baseline_measurements
    return result


def validate_plan(plan):
    require(isinstance(plan, dict), "packing plan must be an object")
    family = plan.get("gpu_family", "H20")
    expected = prepared_plan(gpu_family=family, total_cards=plan.get("total_cards", 8))
    if family == "A100":
        require(plan.get("local_cards") == expected["local_cards"] and plan.get("memory_capacity_gib_range") == [75, 85],
                "A100 preparation topology or 80GiB capacity differs")
    for name in ("schema", "status", "authority", "allocator_config",
                 "allocator_settings_verification", "speedup", "whole_card_headroom_status"):
        require(plan.get(name) == expected[name], "prepared packing policy " + name + " differs")
    require(plan.get("submission_authorized") is False,
            "prepared resource plan must not claim submission authority")
    for name in ("packing", "total_cards"):
        require(type(plan.get(name)) is int and plan[name] == expected[name],
                "prepared physical resource policy differs: " + name)
    for name in ("per_process_memory_fraction", "total_allocator_fraction",
                 "minimum_whole_card_headroom_fraction"):
        value = plan.get(name)
        require(type(value) in (int, float) and math.isfinite(value) and value == expected[name],
                "prepared allocator resource policy differs: " + name)
    require(math.isclose(plan["total_allocator_fraction"],
                         plan["packing"] * plan["per_process_memory_fraction"], rel_tol=0, abs_tol=1e-12),
            "per-process and combined allocator budgets disagree")
    return plan


def load_plan(path):
    return validate_plan(json.loads(Path(path).read_text(encoding="utf-8")))


def prepare_environment(plan, *, environ=None):
    """Mutate the target child environment before that child imports torch."""
    validate_plan(plan)
    target = os.environ if environ is None else environ
    previous = target.get("PYTORCH_CUDA_ALLOC_CONF")
    target["PYTORCH_CUDA_ALLOC_CONF"] = plan["allocator_config"]
    return {"allocator_config_requested": plan["allocator_config"],
            "allocator_config_previous": previous,
            "expandable_segments_effective_status": "REQUESTED_UNVERIFIED"}


def configure_allocator(torch, plan):
    """Apply only the allocator cap before model load; caller owns actual GPU GO.

    This function is invoked in a future worker process, never by package
    preparation. An unsupported expandable-segments warning remains visible;
    the native per-process cap must still apply, with no unbounded fallback.
    """
    validate_plan(plan)
    require(os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == plan["allocator_config"],
            "allocator environment must be set before importing torch")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "allocator cap requires exactly one visible CUDA device")
    properties = torch.cuda.get_device_properties(0)
    total = int(properties.total_memory)
    family = plan.get("gpu_family", "H20")
    low, high = (75, 85) if family == "A100" else (90, 100)
    require(low * 2**30 <= total <= high * 2**30,
            "prepared packing device memory differs from authorized " + family + " capacity")
    if family == "A100":
        require("A100" in str(getattr(properties, "name", "")).upper(),
                "prepared packing requires an actual A100 device")
    backend_reader = getattr(torch.cuda, "get_allocator_backend", None)
    if backend_reader is None:
        backend_reader = getattr(getattr(torch.cuda, "memory", None), "get_allocator_backend", None)
    require(callable(backend_reader) and backend_reader() == "native",
            "prepared per-process cap requires the native CUDA allocator")
    setter = getattr(torch.cuda, "set_per_process_memory_fraction", None)
    require(callable(setter), "required CUDA allocator cap API is unavailable")
    fraction = plan["per_process_memory_fraction"]
    setter(fraction, 0)
    getter = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    if getter is None:
        getter = getattr(getattr(torch.cuda, "memory", None), "get_per_process_memory_fraction", None)
    actual = float(getter(0)) if callable(getter) else None
    require(actual is None or math.isclose(actual, fraction, rel_tol=0, abs_tol=1e-9),
            "applied allocator fraction differs from the requested cap")
    return {"plan_schema": SCHEMA, "plan_status": plan["status"],
        "preparation_authority": plan["authority"], "plan_submission_authorized": False,
        "packing": plan["packing"], "physical_cards": plan["total_cards"],
        "gpu_family": family,
        "allocator_backend": "native", "allocator_config_requested": plan["allocator_config"],
        "expandable_segments_effective_status": "REQUESTED_UNVERIFIED",
        "per_process_memory_fraction_requested": fraction,
        "per_process_memory_fraction_readback": actual,
        "fraction_readback_status": "PUBLIC_API_READBACK" if actual is not None else "PUBLIC_API_UNAVAILABLE",
        "per_process_cap_applied": True,
        "total_memory_bytes": total, "per_process_allocator_limit_bytes": int(total * fraction),
        "combined_allocator_budget_fraction": plan["total_allocator_fraction"],
        "minimum_whole_card_headroom_fraction": plan["minimum_whole_card_headroom_fraction"],
        "whole_card_headroom_status": "UNMEASURED", "speedup": "UNMEASURED",
        "non_pytorch_cuda_memory_included_in_cap": False}
