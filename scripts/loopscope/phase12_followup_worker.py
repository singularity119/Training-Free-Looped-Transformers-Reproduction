#!/usr/bin/env python3
"""Frozen five-benchmark raw acquisition and synthetic long-budget preflight.

This side entry preserves the original three-benchmark worker and numerical
runtime. It never imports answer extractors or opens scoring assets.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import sys
import time


def bootstrap_packing_environment(argv):
    """Read only the resource plan before tflt's package init imports torch.nn."""
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--packing-plan", type=Path)
    arguments, _ = early.parse_known_args(argv)
    if arguments.packing_plan is None:
        return None
    if "torch" in sys.modules:
        raise ValueError("packing allocator environment must precede the torch import")
    # This module is deliberately stdlib-only. Loading its exact local source
    # avoids importing tflt.__init__ (which imports torch.nn via wrapper.py).
    import importlib.util
    path = Path(__file__).resolve().parents[2] / "src/tflt/loopscope/phase12_followup_packing.py"
    spec = importlib.util.spec_from_file_location("phase12_packing_bootstrap", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    plan = module.load_plan(arguments.packing_plan)
    module.prepare_environment(plan)
    return plan


if __name__ == "__main__":
    bootstrap_packing_environment(sys.argv[1:])
_ALLOCATOR_CONFIG_BEFORE_TFLT_IMPORT = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")

from tflt.loopscope.phase12_followup_acquisition import (
    CELLS, EOS_IDS, MAX_LENGTH, RAW_SCHEMA, SAMPLING, SEED,
    GeneratedOnlyPresencePenalty, assigned_work, load_inputs, prepare_row,
    require, schedule, selected_cells, validate_raw,
)


def legacy_worker():
    # Delayed import keeps this module and all local tests independent of CUDA.
    import phase12_worker
    return phase12_worker


def generation_options(budget, *, synthetic=False, minimum=0):
    require(type(budget) is int and (budget in (32768, 38912) or
            synthetic and 0 < budget <= 38912), "generation budget outside frozen contract")
    require(type(minimum) is int and 0 <= minimum <= budget and
            (synthetic or minimum == 0), "forced output is synthetic-only")
    options = {name: value for name, value in SAMPLING.items()
               if name not in ("presence_penalty", "presence_penalty_scope")}
    options.update(max_new_tokens=budget, eos_token_id=list(EOS_IDS))
    if minimum:
        options["min_new_tokens"] = minimum
    return options


def require_h20_96g(env):
    require("H20" in env["gpu"].upper(), "only authorized H20 is permitted")
    # CUDA reports physical bytes, with small driver/reserved-memory variation.
    require(90 * 2**30 <= env["total_memory_bytes"] <= 100 * 2**30,
            "authorized H20 96G capacity differs;141G is not a substitute")


@contextmanager
def audit_processor_order(model, presence):
    """Observe the effective HF list, rather than assuming custom-call ordering."""
    had_own = "_get_logits_processor" in model.__dict__
    old_own = model.__dict__.get("_get_logits_processor")
    original = model._get_logits_processor
    evidence = {"processor_order_verified": False}

    def observed(*args, **kwargs):
        processors = original(*args, **kwargs)
        names = [type(processor).__name__ for processor in processors]
        require(sum(processor is presence for processor in processors) == 1,
                "generated-only presence processor missing or repeated")
        position = next(i for i, processor in enumerate(processors) if processor is presence)
        for name in ("TemperatureLogitsWarper", "TopKLogitsWarper", "TopPLogitsWarper"):
            require(names.count(name) == 1 and position < names.index(name),
                    "presence penalty must precede temperature/top-k/top-p")
        evidence.update(processor_order_verified=True, effective_logits_processor_order=names,
                        presence_penalty=1.5,
                        presence_penalty_scope="generated_only_unique_additive_before_warpers")
        return processors

    model._get_logits_processor = observed
    try:
        yield evidence
    finally:
        if had_own:
            model._get_logits_processor = old_own
        else:
            del model._get_logits_processor


class GenerationProgress:
    """Closed scalar-only progress every4096 generated-prefix tokens."""
    def __init__(self, torch, root, sequence, planned, prompt_length, total_memory_bytes,
                 resource_policy=None):
        self.torch, self.root, self.sequence = torch, Path(root), sequence
        self.planned, self.prompt_length = planned, prompt_length
        self.total_memory_bytes = total_memory_bytes
        self.resource_policy = resource_policy
        self.started, self.reported = time.monotonic(), set()

    def __call__(self, input_ids, scores):
        generated = input_ids.shape[-1] - self.prompt_length
        require(generated >= 0, "generated prefix shorter than input")
        if generated % 4096 == 0 and generated not in self.reported:
            self.reported.add(generated)
            destination = self.root / "generation-progress"
            destination.mkdir(exist_ok=True)
            payload = {"status": "GENERATION_ACTIVE", "sequence": self.sequence,
                "identity": self.planned["identity"], "cell_key": self.planned["cell_key"],
                "rollout_id": self.planned["rollout_id"], "seed": self.planned["seed"],
                "generated_prefix_tokens": generated, "prompt_token_length": self.prompt_length,
                "max_new_tokens": self.planned["max_new_tokens"],
                "elapsed_seconds": time.monotonic() - self.started,
                "peak_allocated_bytes": int(self.torch.cuda.max_memory_allocated()),
                "peak_reserved_bytes": int(self.torch.cuda.max_memory_reserved()),
                "total_memory_bytes": self.total_memory_bytes, "target_gold_loaded": False}
            if self.resource_policy is not None:
                payload["resource_policy"] = self.resource_policy
            legacy_worker().write_json(destination /
                ("record-%06d-step-%06d.json" % (self.sequence, generated)), payload)
            print(json.dumps({"event": "generation_progress", **payload}), flush=True)
        return scores


def synthetic_cases(specs):
    require(isinstance(specs, list) and bool(specs), "synthetic preflight specs must be nonempty")
    result = []
    for index, spec in enumerate(specs):
        require(isinstance(spec, dict) and not set(spec).difference(
            {"cell_key", "max_new_tokens", "min_new_tokens", "prompt_tokens"}), "unknown preflight option")
        cell_key, budget = spec["cell_key"], spec["max_new_tokens"]
        minimum, prompt_tokens = spec.get("min_new_tokens", 0), spec.get("prompt_tokens", 128)
        require(cell_key in CELLS and type(prompt_tokens) is int and 32 <= prompt_tokens <= 8192,
                "invalid preflight cell or synthetic prompt length")
        generation_options(budget, synthetic=True, minimum=minimum)
        require(budget < 32768 or minimum == budget,
                "long-budget preflight must force full output;early EOS is insufficient")
        benchmark = "aime2025" if budget == 38912 else "autologi"
        identity = "synthetic-followup/preflight-%03d" % index
        planned = {"identity": identity, "canonical_index": index, "benchmark": benchmark,
            "task": "synthetic_length_capacity", "cell_key": cell_key,
            "cell_id": selected_cells(benchmark)[cell_key]["cell_id"], "rollout_index": 0,
            "rollout_id": identity + "/rollout-000", "seed": SEED + 64 * index,
            "max_new_tokens": budget}
        row = {"identity": identity, "canonical_index": index, "benchmark": benchmark,
            "task": planned["task"], "engineering_synthetic": True,
            "user_message": "Synthetic token capacity exercise only."}
        result.append((row, planned, minimum, prompt_tokens))
    return result


def synthetic_prompt(row, tokenizer, target_tokens, budget):
    """Use a complete native chat prompt of at least the declared synthetic size."""
    prefix = "Synthetic capacity exercise. Continue listing the word blue. "
    low, high = 0, target_tokens * 2
    prepared = prepare_row(dict(row, user_message=prefix + "blue " * high), tokenizer, budget)
    while len(prepared["input_ids"]) < target_tokens:
        high *= 2
        prepared = prepare_row(dict(row, user_message=prefix + "blue " * high), tokenizer, budget)
    while low < high:
        middle = (low + high) // 2
        current = prepare_row(dict(row, user_message=prefix + "blue " * middle), tokenizer, budget)
        if len(current["input_ids"]) < target_tokens:
            low = middle + 1
        else:
            high, prepared = middle, current
    prepared = prepare_row(dict(row, user_message=prefix + "blue " * low), tokenizer, budget)
    require(len(prepared["input_ids"]) >= target_tokens and
            len(prepared["input_ids"]) + budget <= MAX_LENGTH,
            "synthetic native prompt does not cover the requested input tail")
    return prepared


def acquire(torch, model, tokenizer, row, cell, options, progress):
    from transformers import LogitsProcessorList
    from tflt.wrapper import looped_model
    from tflt.loopscope.phase11_adapter import generation_forward_context
    from tflt.loopscope.phase11_runtime import make_runtime
    from run_phase11_accuracy import make_loop_config, runtime_telemetry
    from tflt.loopscope.phase11_accuracy import termination

    tokens = row["input_ids"]
    require(tokenizer.encode(row["prompt"], add_special_tokens=False) == tokens,
            "tokenizer and complete native chat projection differ")
    require(len(tokens) + options["max_new_tokens"] <= MAX_LENGTH,
            "untruncated prompt plus frozen output budget exceeds context")
    runtime = make_runtime(cell)
    require((runtime is None) == (cell["arm"] != "Online"), "unexpected spectral runtime")
    manager = nullcontext() if cell["arm"] == "Native" else looped_model(model, make_loop_config(cell, runtime))
    inputs = torch.tensor([tokens], dtype=torch.long, device=model.device)
    attention = torch.ones_like(inputs)
    calls = legacy_worker().LayerCalls(model)
    presence = GeneratedOnlyPresencePenalty(len(tokens))
    try:
        with audit_processor_order(model, presence) as processor_proof:
            with manager, generation_forward_context(model, runtime, row["identity"], tokens,
                    attention_mask=[1] * len(tokens), special_ids=tokenizer.all_special_ids,
                    pad_token_id=tokenizer.pad_token_id) as lifecycle:
                generated = model.generate(input_ids=inputs, attention_mask=attention,
                    pad_token_id=tokenizer.pad_token_id,
                    logits_processor=LogitsProcessorList([presence, progress]), **options)[0].tolist()
        require(processor_proof["processor_order_verified"], "effective sampling order was not observed")
        require(generated[:len(tokens)] == tokens, "generated sequence changed the full prompt")
        ids = generated[len(tokens):]
        proof = calls.validate(cell, lifecycle)
        if runtime is not None:
            proof["online"] = runtime_telemetry(runtime)
        proof.update(prefill_count=lifecycle["prefill_count"], decode_count=lifecycle["decode_count"],
            prefill_input_tokens=len(tokens), cache_growth_closed=True,
            last_cache_length=lifecycle["forwards"][-1]["cache_length_after"], **processor_proof)
        return {"raw_completion": tokenizer.decode(ids, skip_special_tokens=True),
            "generated_text_with_special_tokens": tokenizer.decode(ids, skip_special_tokens=False),
            "generated_token_ids": ids, **termination(ids, EOS_IDS, options["max_new_tokens"]),
            "runtime_evidence": proof}
    finally:
        calls.close()


def run(args):
    # Environment must be fixed before any torch import; the cap itself is
    # applied below before the legacy loader allocates model weights on CUDA.
    from tflt.loopscope.phase12_followup_packing import (
        configure_allocator, load_plan, prepare_environment,
    )
    packing_plan_path = getattr(args, "packing_plan", None)
    packing_plan = load_plan(packing_plan_path) if packing_plan_path is not None else None
    if packing_plan is not None:
        require(args.packing == packing_plan["packing"] and args.world_size == packing_plan["total_cards"] and args.preflight_specs is None,
                "worker topology must match explicit resource plan")
        require("torch" not in sys.modules or
                _ALLOCATOR_CONFIG_BEFORE_TFLT_IMPORT == packing_plan["allocator_config"],
                "packing allocator environment must precede the torch import")
        prepare_environment(packing_plan)
    else:
        require(args.packing == 1, "packing two requires an explicit prepared resource plan")
    from run_phase11_accuracy import ForwardTiming
    legacy = legacy_worker()
    synthetic = args.preflight_specs is not None
    require(args.world_size in (1, 6, 8, 16) and 0 <= args.rank < args.world_size,
            "invalid physical rank/world size")
    require(synthetic or args.world_size == (packing_plan["total_cards"] if packing_plan else 8), "formal topology differs from resource plan")
    require(args.packing in (1, 2, 3) and 0 <= args.slot < args.packing, "invalid worker packing/slot")
    require(not synthetic or args.world_size == 1 and args.rank == 0,
            "synthetic preflight uses one physical worker")
    selection = json.loads(args.selection_file.read_text()) if args.selection_file else None
    if synthetic:
        require(selection is None, "synthetic preflight cannot load formal missing selections")
        cases = synthetic_cases(json.loads(args.preflight_specs.read_text()))
        work = [item for _, item, _, _ in cases]
        rows = None
    else:
        require(args.inference_dir is not None, "formal inference root is required")
        rows = load_inputs(args.inference_dir)
        population_path = getattr(args, "population_plan", None)
        if population_path is None:
            planned = schedule(rows)
        else:
            from tflt.loopscope.phase12_followup_population import schedule_for_plan
            planned = schedule_for_plan(rows, json.loads(population_path.read_text()))
        work = assigned_work(planned, args.world_size, args.rank, args.packing, args.slot, selection)
        cases = None
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    source_info = Path(__file__).resolve().parents[2] / "bundle-info.json"
    source = json.loads(source_info.read_text()) if source_info.exists() else {"source_commit": args.source_commit}
    allocation = {"rank": args.rank, "world_size": args.world_size, "packing": args.packing,
                  "slot": args.slot, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    started = time.monotonic()
    legacy.write_json(root / "command_args.json", {"argv": sys.argv,
        "engineering_synthetic": synthetic, "inference_dir": str(args.inference_dir),
        "preflight_specs": str(args.preflight_specs), "selection_file": str(args.selection_file),
        "sampling": SAMPLING, "ordinary_max_new_tokens": 32768, "aime_max_new_tokens": 38912,
        "packing_plan": str(packing_plan_path) if packing_plan_path is not None else None,
        "resource_policy_requested": packing_plan,
        "allocator_environment": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "assigned_count": len(work), "source": source, **allocation, "target_gold_loaded": False})
    completed, total_tokens, timing, torch, peak_reserved = 0, 0, None, None, 0
    stage, item, coverage, resource_policy = "runtime_load", None, [], None
    with legacy.interrupt_on_termination(), (root / "records.jsonl").open("x", encoding="utf-8") as records:
        try:
            if packing_plan is not None:
                stage = "allocator_configuration"
                import torch as allocator_torch
                resource_policy = configure_allocator(allocator_torch, packing_plan)
                stage = "runtime_load"
            torch, model, tokenizer, env = legacy.load_runtime(args.model_dir, packing_plan.get("gpu_family", "H20") if packing_plan else "H20")
            if packing_plan and packing_plan.get("gpu_family") == "A100":
                require("A100" in env["gpu"].upper() and 75 * 2**30 <= env["total_memory_bytes"] <= 85 * 2**30,
                        "authorized A100 80G capacity differs")
            else:
                require_h20_96g(env)
            env.update(allocation, sampling=SAMPLING, acquisition_contract="phase12-five-bench-20261028")
            if resource_policy is not None:
                env["resource_policy"] = resource_policy
            legacy.write_json(root / "env.json", env)
            timing, prepared = ForwardTiming(torch, model, "phase12-followup"), {}
            for position, item in enumerate(work):
                index, budget = item["canonical_index"], item["max_new_tokens"]
                stage = "tokenization"
                minimum = 0
                if synthetic:
                    source_row, _, minimum, target_tokens = cases[position]
                    row = synthetic_prompt(source_row, tokenizer, target_tokens, budget)
                else:
                    if index not in prepared:
                        prepared[index] = prepare_row(rows[index], tokenizer, budget)
                    row = prepared[index]
                cell = selected_cells(item["benchmark"])[item["cell_key"]]
                if synthetic:
                    cell = dict(cell, max_new_tokens=budget)
                options = generation_options(budget, synthetic=synthetic, minimum=minimum)
                stage = "generation"
                torch.manual_seed(item["seed"])
                torch.cuda.manual_seed_all(item["seed"])
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                began = time.monotonic()
                progress = GenerationProgress(torch, root, completed + 1, item,
                    len(row["input_ids"]), env["total_memory_bytes"], resource_policy=resource_policy)
                result = acquire(torch, model, tokenizer, row, cell, options, progress)
                torch.cuda.synchronize()
                elapsed = time.monotonic() - began
                record = {"schema": RAW_SCHEMA, **item, "cell": cell, "status": "OK",
                    "engineering_synthetic": synthetic, "prompt_token_length": len(row["input_ids"]),
                    "input_token_ids": row["input_ids"], "elapsed_seconds": elapsed,
                    "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                    "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                    "worker_process_elapsed_hours": elapsed / 3600,
                    "effective_generation": options, "target_gold_loaded": False,
                    **allocation, **result, **timing.summary()}
                if resource_policy is not None:
                    record["resource_policy"] = resource_policy
                peak_reserved = max(peak_reserved, record["peak_reserved_bytes"])
                if not synthetic:
                    validate_raw(record, item, row)
                else:
                    require(minimum == 0 or result["generated_token_count"] == budget,
                            "forced synthetic output did not reach its full frozen cap")
                    coverage.append({"identity": item["identity"], "cell_key": item["cell_key"],
                        "max_new_tokens": budget, "min_new_tokens": minimum,
                        "prompt_token_length": len(row["input_ids"]),
                        "generated_token_count": result["generated_token_count"],
                        "peak_allocated_bytes": record["peak_allocated_bytes"],
                        "peak_reserved_bytes": record["peak_reserved_bytes"],
                        "elapsed_seconds": elapsed,
                        "processor_order_verified": result["runtime_evidence"]["processor_order_verified"]})
                stage = "raw_write"
                progress_record = {
                    "status": "RECORD_COMMITTED", "completed": completed + 1, "assigned_count": len(work),
                    "elapsed_seconds": time.monotonic() - started,
                    "generated_tokens": total_tokens + result["generated_token_count"],
                    "latest_generated_tokens": result["generated_token_count"],
                    "identity": item["identity"], "cell_key": item["cell_key"],
                    "rollout_id": item["rollout_id"], "seed": item["seed"],
                    "peak_allocated_bytes": record["peak_allocated_bytes"],
                    "peak_reserved_bytes": record["peak_reserved_bytes"],
                    "total_memory_bytes": env["total_memory_bytes"], **allocation, "target_gold_loaded": False}
                if resource_policy is not None:
                    progress_record["resource_policy"] = resource_policy
                legacy.persist_record(root, completed + 1, record, progress_record)
                records.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                records.flush()
                completed += 1
                total_tokens += result["generated_token_count"]
                print(json.dumps({"event": "record_committed", **item, "completed": completed,
                    "assigned_count": len(work), "generated_tokens": result["generated_token_count"],
                    **allocation}), flush=True)
            elapsed = time.monotonic() - started
            summary = {"status": "RAW_COMPLETE", "completed": completed, "assigned_count": len(work),
                "generated_tokens": total_tokens, "elapsed_seconds": elapsed,
                "worker_process_elapsed_hours": elapsed / 3600,
                "generated_tokens_per_second": total_tokens / elapsed,
                "engineering_synthetic": synthetic, "oom_count": 0, "source": source,
                "max_peak_reserved_bytes": peak_reserved, "total_memory_bytes": env["total_memory_bytes"],
                "memory_headroom_fraction": (env["total_memory_bytes"] - peak_reserved) / env["total_memory_bytes"],
                **allocation, "target_gold_loaded": False}
            if resource_policy is not None:
                summary["resource_policy"] = resource_policy
            if synthetic:
                summary.update(preflight_cases=coverage,
                    long_budget_coverage=sorted({case["max_new_tokens"] for case in coverage
                        if case["max_new_tokens"] >= 32768 and case["min_new_tokens"] == case["max_new_tokens"]
                        and case["generated_token_count"] == case["max_new_tokens"]}),
                    full_length_forced_verified=bool([case for case in coverage
                        if case["max_new_tokens"] >= 32768]) and all(
                        case["min_new_tokens"] == case["max_new_tokens"] == case["generated_token_count"]
                        for case in coverage if case["max_new_tokens"] >= 32768))
            legacy.write_json(root / "summary.json", summary)
        except BaseException as exc:
            failure = {"status": "ENGINEERING_FAILED", "stage": stage,
                "exception_type": type(exc).__name__, "reason": str(exc), "assignment": item,
                "completed": completed, "elapsed_seconds": time.monotonic() - started,
                "oom_count": int("out of memory" in str(exc).lower()),
                **allocation, "engineering_synthetic": synthetic, "target_gold_loaded": False}
            if resource_policy is not None:
                failure["resource_policy"] = resource_policy
            if item is not None:
                # Failure evidence is explicit, and does not masquerade as a reusable raw.
                records.write(json.dumps({**item, **failure, "raw_completion": None}) + "\n")
                records.flush()
            legacy.write_json(root / "failure.json", failure)
            raise
        finally:
            if timing is not None:
                timing.close()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--inference-dir", type=Path)
    for key in ("model-dir", "output-dir"):
        result.add_argument("--" + key, type=Path, required=True)
    result.add_argument("--rank", type=int, default=0)
    result.add_argument("--world-size", type=int, choices=(1, 6, 8, 16), default=8)
    result.add_argument("--packing", type=int, choices=(1, 2, 3), default=1)
    result.add_argument("--slot", type=int, default=0)
    result.add_argument("--selection-file", type=Path)
    result.add_argument("--population-plan", type=Path)
    result.add_argument("--packing-plan", type=Path,
                        help="explicit prepare-only packing-two allocator policy;does not grant submission authority")
    result.add_argument("--preflight-specs", type=Path,
                        help="explicit synthetic-only prompt/cell/length cases;never formal test outputs")
    result.add_argument("--source-commit")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
