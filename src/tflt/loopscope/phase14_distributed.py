"""Gate B: 16-rank DP, accum1; micro32/global512 or FULL micro16/global256."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import resource
import shutil
import socket
import subprocess
import threading
import time
import sys
import tempfile

import torch
from tqdm import tqdm
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer

from .phase14_model import Phase14LoopModel
from .phase14_train import FP32MasterAdamW, forward_batch, evaluate, write_json
from .phase14_loss import residual_penalty_sums, normalized_objective, lr_sequence
from .phase14_distributed_data import load_distributed_rows


def summed(values, dtype=torch.float64):
    t = torch.tensor(values, dtype=dtype, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.cpu().tolist()


def reduction_preflight():
    rank = dist.get_rank()
    p = torch.tensor([.3, -.2], device="cuda", dtype=torch.float64, requires_grad=True)
    n = rank + 1
    tokens = int(summed([n], torch.int64)[0])
    ce = n * ((p - (rank + 1) / 17) ** 2).sum()
    reg = (rank + 2) * p.square().sum()
    loss = ce / tokens + .1 * reg / 32
    loss.backward()
    dist.all_reduce(p.grad)
    reference = sum(2 * (r + 1) * (p.detach() - (r + 1) / 17) / tokens
                    + .1 * 2 * (r + 2) * p.detach() / 32 for r in range(16))
    torch.testing.assert_close(p.grad, reference, atol=1e-12, rtol=1e-12)
    # Exercise the actual chunked reduction + CPU master update on unequal ranks.
    probe = torch.nn.Parameter(torch.tensor([.3, -.2], device="cuda", dtype=torch.bfloat16))
    opt = FP32MasterAdamW([probe], lr=5e-6)
    probe.grad = torch.tensor([rank + 1, -(rank + 2)], device="cuda", dtype=torch.bfloat16) / 256
    expected = torch.nn.Parameter(opt.masters[0].detach().clone())
    expected.grad = torch.tensor([136., -152.]) / 256
    reference_opt = torch.optim.AdamW([expected], lr=5e-6, betas=(.9, .999), eps=1e-8,
                                     weight_decay=0, foreach=False)
    torch.nn.utils.clip_grad_norm_([expected], 1.0, error_if_nonfinite=True, foreach=False)
    reference_opt.step()
    reduced_step(opt, 5e-6)
    torch.testing.assert_close(opt.masters[0], expected, atol=1e-8, rtol=1e-7)
    synchronization_check(opt)
    return {"world_size": 16, "unequal_local_tokens": True, "global_tokens": tokens,
            "actual_cpu_master_update_checked": True,
            "max_gradient_error": float((p.grad - reference).abs().max()),
            "reduction": "SUM, local numerator/global denominator, no world-size rescale"}


class Telemetry:
    def __init__(self, local_rank):
        self.index = str(local_rank)
        self.rows = []
        self.stop = threading.Event()

    def sample(self):
        try:
            p = subprocess.run(["nvidia-smi", "-i", self.index,
                "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5)
            if p.returncode == 0:
                self.rows.append([float(v.strip()) for v in p.stdout.strip().splitlines()[0].split(",")])
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass

    def start(self):
        def worker():
            while not self.stop.is_set():
                self.sample()
                self.stop.wait(1)
        self.thread = threading.Thread(target=worker, daemon=True)
        self.thread.start()

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=6)
        return {"gpu_utilization_samples": len(self.rows),
                "gpu_utilization_mean": sum(x[0] for x in self.rows) / len(self.rows) if self.rows else None,
                "gpu_utilization_peak": max((x[0] for x in self.rows), default=None),
                "nvml_sampled_device_peak_bytes": max((x[1] * 2**20 for x in self.rows), default=None)}


def reduced_step(optimizer, lr):
    """SUM FP32 chunks directly into CPU masters; never allocate full FP32 CUDA grads."""
    communication = 0.0
    transfer = 0.0
    chunk = 4 * 1024 * 1024  # 16 MiB; FULL mb32 already approaches device capacity.
    for p, master in zip(optimizer.parameters, optimizer.masters):
        master.grad = torch.empty_like(master)
        target = master.grad.view(-1)
        source = p.grad.view(-1) if p.grad is not None else None
        for begin in range(0, p.numel(), chunk):
            end = min(begin + chunk, p.numel())
            buf = torch.zeros(end - begin, device=p.device, dtype=torch.float32)
            if source is not None:
                buf.copy_(source[begin:end])
            torch.cuda.synchronize()
            start = time.monotonic()
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
            torch.cuda.synchronize()
            communication += time.monotonic() - start
            start = time.monotonic()
            target[begin:end].copy_(buf)
            transfer += time.monotonic() - start
            del buf
        p.grad = None
    start = time.monotonic()
    norm = torch.nn.utils.clip_grad_norm_(optimizer.masters, 1.0, error_if_nonfinite=True, foreach=False)
    for group in optimizer.optimizer.param_groups:
        group["lr"] = lr
    optimizer.optimizer.step()
    with torch.no_grad():
        for p, master in zip(optimizer.parameters, optimizer.masters):
            p.copy_(master)
    torch.cuda.synchronize()
    return float(norm), communication, transfer + time.monotonic() - start


def synchronization_check(optimizer):
    # Direct representative values, never content digests or sampled data text.
    pieces = []
    for i, p in enumerate(optimizer.parameters):
        for t in ((optimizer.masters[i], p) if hasattr(optimizer, "masters") else (p,)):
            flat = t.detach().view(-1)
            pieces.append(flat[[0, flat.numel() // 2, flat.numel() - 1]].to(device="cuda", dtype=torch.float32))
    actual = torch.cat(pieces)
    reference = actual.clone()
    dist.broadcast(reference, 0)
    error = (actual - reference).abs().max()
    dist.all_reduce(error, op=dist.ReduceOp.MAX)
    if not torch.isfinite(error) or float(error) > 1e-7:
        raise RuntimeError("RANK_MASTER_OR_WEIGHT_SYNC_FAILED")
    return float(error)


def global_evaluate(model, rows, members, specials, chunk, progress):
    local = evaluate(model, rows, members, specials, chunk, progress)
    names = ["unmapped", "original_answer", "appended_final", "eos"]
    values = [local["samples"], local["ce_sum"], local["tokens"]]
    for name in names:
        v = local["segments"][name]
        values.extend([v["ce_sum"], v["tokens"]])
    total = summed(values)
    if int(total[0]) != 1500:
        raise RuntimeError("DEV1500_COVERAGE")
    return {"samples": int(total[0]), "ce_sum": total[1], "tokens": int(total[2]),
            "token_weighted_ce": total[1] / total[2],
            "segments": {name: {"ce_sum": total[3 + 2 * i], "tokens": int(total[4 + 2 * i]),
                                "ce": total[3 + 2 * i] / total[4 + 2 * i] if total[4 + 2 * i] else None}
                         for i, name in enumerate(names)}}


def run(config, output):
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    microbatch = config.get("microbatch", 32)
    accumulation = config.get("accumulation", 1)
    gpu_probe = (config["mode"] == "gpu_adam_probe" and config["scope"] == "FULL"
                 and (config["loss"], config.get("beta", 0), config.get("s_ref")) in {
                     ("CE", 0, None), ("SP", 0.029157070459789915, 846.3500939524337)}
                 and (microbatch, accumulation) in {(4, 4), (8, 2), (16, 1)})
    gpu_epoch = (config["mode"] in {"epoch_preflight", "full_epoch"} and
                 config.get("optimizer") == "sharded_gpu_adamw" and (microbatch, accumulation) == (8, 2))
    if not (gpu_probe or gpu_epoch) and (microbatch, accumulation) != (32, 1) and not (
            config["scope"] == "FULL" and (microbatch, accumulation) == (16, 1)):
        raise ValueError("UNAUTHORIZED_MICROBATCH_ACCUMULATION")
    rank_samples = microbatch * accumulation
    epoch_mode = config["mode"] in {"epoch_preflight", "full_epoch"}
    formal = config["mode"] == "full_epoch"
    if epoch_mode and ((config["scope"], microbatch, accumulation, config["lr"]) != ("FULL", *( (8, 2) if gpu_epoch else (16, 1) ), 1e-5)
            or (config["loss"], config.get("beta", 0), config.get("s_ref")) not in {
                ("CE", 0, None), ("SP", 0.029157070459789915, 846.3500939524337),
                ("FROB", 0.013247337533401583, 846.3500939524337)}):
        raise ValueError("GATE_C_RECIPE_MISMATCH")
    global_batch = world * rank_samples
    rank_dir = output / f"rank{rank:02d}"
    rank_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()

    def progress(stage, completed=0, total=1, **kw):
        write_json(rank_dir / "progress.json", {"stage": stage, "completed": completed,
            "total": total, "unix_time": time.time(), "elapsed_seconds": time.monotonic() - started, **kw})

    progress("loading")
    torch.manual_seed(1401)
    torch.cuda.manual_seed_all(1401)
    tokenizer = AutoTokenizer.from_pretrained(config["data_root"] + "/tokenizer", local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(config["model_path"], torch_dtype=torch.bfloat16,
                                              local_files_only=True, attn_implementation="sdpa").cuda()
    model = Phase14LoopModel(base, scope=config["scope"], checkpoint_layers=True)
    for p in model.parameters():
        dist.broadcast(p.data, 0)
    rows, ids, membership = load_distributed_rows(config["data_root"], config["format_root"], rank, world, rank_samples, full_epoch=epoch_mode)
    membership.update(microbatch=microbatch, accumulation=accumulation,
                      logical_rank_samples_per_update=rank_samples)
    write_json(rank_dir / "membership.json", membership)
    device = torch.cuda.get_device_properties(local_rank)
    write_json(rank_dir / "environment.json", {"rank": rank, "world": world, "local_rank": local_rank,
        "hostname": socket.gethostname(), "gpu": device.name, "memory": device.total_memory,
        "torch": torch.__version__, "cuda": torch.version.cuda, "threads": torch.get_num_threads(),
        "trainable_numel": sum(p.numel() for p in model.trainable_parameters())})
    specials = tokenizer.all_special_ids
    lr_mode = config["mode"] == "distributed_lr"
    if epoch_mode:
        baseline = global_evaluate(model, rows, ids["dev"], specials, 64, progress) if formal else None
        batches = ids["lr_batches"] if formal else [ids["lr_batches"][0], ids["lr_batches"][-1]]
        schedule = lr_sequence(124619, config["lr"], batch_size=global_batch) if formal else [1e-5, 1e-5]
    elif lr_mode:
        baseline = global_evaluate(model, rows, ids["dev"], specials, 64, progress)
        batches = ids["lr_batches"]
        schedule = lr_sequence(8192, config["lr"], batch_size=global_batch)
    else:
        baseline = None
        if config["shape"] == "capacity":
            batches = [ids["resource"]] * (2 if config["loss"] == "SP" else 1)
        else:
            batches = ids["natural_batches"]
        schedule = [5e-6] * len(batches)
    write_json(rank_dir / "learning_rates.json", schedule)
    if gpu_probe or gpu_epoch:
        from .phase14_gpu_adam import GPUAdam, verify_sharded_update
        write_json(rank_dir / "sharded_update_check.json", verify_sharded_update())
        optimizer = GPUAdam(model.trainable_parameters(), lr=config["lr"])
        if gpu_probe:
            batches = ids["natural_batches"] + [ids["resource"]]
            schedule = [config["lr"]] * len(batches)
            write_json(rank_dir / "learning_rates.json", schedule)
    else:
        optimizer = FP32MasterAdamW(model.trainable_parameters(), lr=config["lr"])
    records = []
    epoch_seen = set()
    bar = tqdm(total=len(batches), desc=config['name'], unit='step', disable=rank != 0,
               file=sys.stdout, miniters=1, mininterval=0)
    for step, members in enumerate(batches):
        model.train()
        expected_samples = (203 if step == len(batches) - 1 else 256) if epoch_mode else global_batch
        expected_local = expected_samples // world + (rank < expected_samples % world)
        if len(members) != expected_local:
            raise RuntimeError("RANK_UPDATE_SAMPLE_COUNT")
        member_parts = [None] * world
        dist.all_gather_object(member_parts, members)
        unique_members = len(set(identity for part in member_parts for identity in part))
        expected_unique = 1 if not (lr_mode or epoch_mode) and config["shape"] == "capacity" else expected_samples
        if gpu_probe and step == len(batches) - 1:
            expected_unique = 1
        if unique_members != expected_unique:
            raise RuntimeError("GLOBAL_MEMBERSHIP_DUPLICATION")
        if epoch_mode:
            current_members = {identity for part in member_parts for identity in part}
            if epoch_seen.intersection(current_members):
                raise RuntimeError("EPOCH_REPLAYED_MEMBER")
            epoch_seen.update(current_members)
        batch = [rows[i] for i in members]
        local_tokens = sum(row["supervised_tokens"] for row in batch)
        local_total = sum(row["total_tokens"] for row in batch)
        ntokens, nall, nsamples = summed([local_tokens, local_total, len(batch)], torch.int64)
        if nsamples != expected_samples:
            raise RuntimeError("GLOBAL_BATCH_MISMATCH")
        optimizer.zero_grad()
        step_start_allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        dist.barrier()
        clock = time.monotonic()
        telemetry = Telemetry(local_rank)
        telemetry.start()
        ce_value, reg_value, seen_tokens, seen_samples, padded_tokens = 0., 0., 0, 0, 0
        for microstep in range(accumulation):
            micro = batch[microstep * microbatch:(microstep + 1) * microbatch]
            if len(micro) != min(microbatch, expected_local - microstep * microbatch):
                raise RuntimeError("INCOMPLETE_MICROBATCH")
            progress("forward_backward", step, len(batches), microstep=microstep + 1,
                     accumulation=accumulation, microbatch=microbatch)
            out, ce = forward_batch(model, micro, specials, 64)
            if ce[1] != sum(row["supervised_tokens"] for row in micro):
                raise RuntimeError("SHIFTED_TOKEN_COUNT")
            seen_tokens += ce[1]
            seen_samples += len(micro)
            padded_tokens += max(len(row["input_ids"]) for row in micro) * len(micro)
            reg = None
            if config["loss"] != "CE":
                reg, count = residual_penalty_sums(out["residuals"], config["s_ref"], config["loss"])
                if count != len(micro) * 2:
                    raise RuntimeError("LOCAL_SAMPLE_K_COUNT")
            # Use this update's full global denominators.
            # zero_grad, reduction, clipping and optimizer run once per update.
            loss = normalized_objective(ce[0], reg, ntokens, nsamples * 2, config.get("beta", 0))
            finite = torch.isfinite(loss).to(dtype=torch.int32)
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise RuntimeError("NONFINITE_LOSS")
            loss.backward()
            ce_value += float(ce[0].detach())
            reg_value += float(reg.detach()) if reg is not None else 0.0
            del out, ce, loss, reg
        if seen_tokens != local_tokens or seen_samples != expected_local:
            raise RuntimeError("ACCUMULATED_UPDATE_COVERAGE")
        torch.cuda.synchronize()
        progress("gradient_sum_optimizer", step, len(batches))
        norm, communication, optimizer_time = (optimizer.step(schedule[step]) if gpu_probe or gpu_epoch
                                                else reduced_step(optimizer, schedule[step]))
        elapsed = time.monotonic() - clock
        util = telemetry.finish()
        wait = time.monotonic()
        dist.barrier()
        wait = time.monotonic() - wait
        max_time = torch.tensor(elapsed, device="cuda", dtype=torch.float64)
        dist.all_reduce(max_time, op=dist.ReduceOp.MAX)
        global_ce, global_reg = summed([ce_value, reg_value])
        sync = synchronization_check(optimizer)
        free, total = torch.cuda.mem_get_info()
        wall_elapsed = time.monotonic() - clock
        wall_max = torch.tensor(wall_elapsed, device="cuda", dtype=torch.float64)
        dist.all_reduce(wall_max, op=dist.ReduceOp.MAX)
        record = {"update": step + 1, "lr": schedule[step], "rank": rank, "samples": len(members),
            "microbatch_per_rank": microbatch, "accumulation": accumulation,
            "microsteps_completed": accumulation, "optimizer_steps_this_update": 1,
            "global_samples": nsamples, "local_supervised_tokens": local_tokens,
            "global_unique_members": unique_members,
            "local_valid_tokens": local_total, "global_supervised_tokens": ntokens,
            "global_valid_tokens": nall, "padded_tokens": padded_tokens,
            "ce": global_ce / ntokens, "regularizer": global_reg / (nsamples * 2),
            "gradient_norm": norm, "sync_max_error": sync, "rank_seconds": elapsed,
            "slowest_rank_seconds": float(max_time), "global_supervised_tps": ntokens / float(max_time),
            "global_valid_tps": nall / float(max_time), "rank_supervised_tps": local_tokens / elapsed,
            "rank_valid_tps": local_total / elapsed,
            "complete_step_seconds": float(wall_max), "rank_complete_step_seconds": wall_elapsed,
            "complete_step_global_supervised_tps": ntokens / float(wall_max),
            "complete_step_global_valid_tps": nall / float(wall_max),
            "complete_step_rank_supervised_tps": local_tokens / wall_elapsed,
            "complete_step_rank_valid_tps": local_total / wall_elapsed,
            "communication_seconds": communication, "optimizer_transfer_seconds": optimizer_time,
            "barrier_wait_seconds": wait, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "device_used_bytes": total - free,
            "device_total_bytes": total, "cpu_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            **util}
        records.append(record)
        if gpu_probe:
            record["step_start_allocated_bytes"] = step_start_allocated
            record["external_device_bytes"] = max(0, total - free - torch.cuda.memory_reserved())
            record["sample_shape"] = "long4352" if step == len(batches) - 1 else "natural"
        write_json(rank_dir / "updates.json", records)
        save_steps = config.get("save_steps", 0)
        if formal and save_steps and (step + 1) % save_steps == 0:
            if rank == 0:
                dest = output / f"checkpoint-{step + 1}"
                with tempfile.TemporaryDirectory(prefix="phase14_periodic_") as scratch:
                    local = Path(scratch) / "checkpoint"
                    model.save_checkpoint(local, metadata=dict(config, completed_updates=step + 1))
                    tokenizer.save_pretrained(local / "tokenizer")
                    base.config.save_pretrained(local / "base_config")
                    dest.mkdir(exist_ok=False)
                    for source in sorted(local.rglob("*")):
                        if source.is_file():
                            target = dest / source.relative_to(local)
                            target.parent.mkdir(exist_ok=True, parents=True)
                            shutil.copyfile(source, target)
                            if target.stat().st_size != source.stat().st_size:
                                raise RuntimeError("PERIODIC_CHECKPOINT_SIZE_MISMATCH")
                    write_json(dest / "complete.json", {"completed_updates": step + 1})
            dist.barrier()
        progress("updated", step + 1, len(batches))
        if rank == 0:
            bar.set_postfix(ce=f"{record['ce']:.4f}", lr=f"{record['lr']:.2e}", refresh=False)
            bar.update(1)
    bar.close()
    optimizer_metadata = optimizer.metadata()
    del optimizer
    torch.cuda.empty_cache()
    coverage = None
    if epoch_mode:
        coverage = {"unique_members": len(epoch_seen), "updates": len(records),
            "samples": sum(r["global_samples"] for r in records),
            "supervised_tokens": sum(r["global_supervised_tokens"] for r in records),
            "total_tokens": sum(r["global_valid_tokens"] for r in records),
            "last_batch": records[-1]["global_samples"]}
        if formal and coverage != {"unique_members": 124619, "updates": 487, "samples": 124619,
                "supervised_tokens": 51704065, "total_tokens": 61776129, "last_batch": 203}:
            raise RuntimeError("FORMAL_EPOCH_COVERAGE_MISMATCH")
        write_json(rank_dir / "coverage.json", coverage)
    dev = global_evaluate(model, rows, ids["dev"], specials, 64, progress) if lr_mode or formal else None
    checkpoint_output = None
    if (lr_mode or epoch_mode) and rank == 0:
        checkpoint_output = Path(tempfile.mkdtemp(prefix="phase14_checkpoint_")) if epoch_mode else output
        model.save_checkpoint(checkpoint_output / "checkpoint", metadata=config)
        if epoch_mode:
            tokenizer.save_pretrained(checkpoint_output / "checkpoint/tokenizer")
            base.config.save_pretrained(checkpoint_output / "checkpoint/base_config")
            sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/loopscope"))
            from phase14_preflight import synthetic
            synthetic_ids, synthetic_mask, _, _ = synthetic()
            model.eval()
            with torch.no_grad():
                reference = model(synthetic_ids, attention_mask=synthetic_mask)["logits"].cpu()
            torch.save(reference, checkpoint_output / "synthetic_reference.pt")
            del reference, synthetic_ids, synthetic_mask
    local_result = {"rank": rank, "records": records, "baseline_dev": baseline, "dev": dev,
                    "optimizer": optimizer_metadata, "coverage": coverage,
                    "elapsed_seconds_total": time.monotonic() - started}
    write_json(rank_dir / "result.json", local_result)
    all_results = [None] * 16
    dist.all_gather_object(all_results, local_result)
    if rank == 0:
        write_json(output / "result.json", {"config": config, "ranks": all_results,
            "world": 16, "microbatch_per_rank": microbatch, "accumulation": accumulation, "global_batch": global_batch,
            "baseline_dev": baseline, "dev": dev,
            "coverage": coverage,
            "measured_update_start": 1 if lr_mode or epoch_mode else (3 if config["shape"] == "natural" else (2 if config["loss"] == "SP" else 1))})
    dist.barrier()

    if gpu_probe:
        last = records[-1]
        # Estimate the next doubled microbatch from the actual longest-batch
        # peak above persistent allocations. Reserve 4 GiB on every device.
        peak = last["peak_allocated_bytes"]
        transient = max(0, peak - last["step_start_allocated_bytes"])
        external = last["external_device_bytes"]
        projected = external + peak + transient
        margin = torch.tensor(last["device_total_bytes"] - projected, device="cuda", dtype=torch.int64)
        dist.all_reduce(margin, op=dist.ReduceOp.MIN)
    del model, base
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    if epoch_mode and rank == 0:
        script = Path(__file__).resolve().parents[3] / "scripts/loopscope/phase14_epoch_reload.py"
        subprocess.run([sys.executable, str(script), "--model-path", config["model_path"],
            "--output", str(output), "--source-root", str(checkpoint_output)], check=True, timeout=600)
        reload_result = json.loads((output / "reload.json").read_text())
        if not reload_result["fresh_process"] or reload_result["pid"] == os.getpid():
            raise RuntimeError("RELOAD_NOT_INDEPENDENT_PROCESS")
    dist.barrier()
    if gpu_probe:
        return int(margin.item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=20))
    if dist.get_world_size() != 16:
        raise RuntimeError("WORLD16_REQUIRED")
    rank = dist.get_rank()
    root = Path(config["output_root"])
    if rank == 0:
        root.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    try:
        check = reduction_preflight()
        if rank == 0:
            write_json(root / "reduction_preflight.json", check)
        completed = []
        skipped = []
        next_margin = None
        for work in config["workloads"]:
            if next_margin is not None and next_margin < 4 * 2**30:
                skipped.append(work["name"])
                continue
            runtime = dict(work, model_path=config["model_path"], data_root=config["data_root"],
                           format_root=config["format_root"])
            output = root / work["name"]
            if rank == 0:
                output.mkdir(parents=True, exist_ok=False)
            dist.barrier()
            next_margin = run(runtime, output)
            completed.append(work["name"])
            if rank == 0 and next_margin is not None:
                write_json(output / "next_capacity.json", {"projected_min_headroom_bytes": next_margin,
                    "required_headroom_bytes": 4 * 2**30})
        if rank == 0:
            write_json(root / "complete.json", {"world": 16, "workloads": len(completed),
                       "completed": completed, "skipped_for_headroom": skipped})
    except Exception as exc:
        import traceback
        import sys
        oom = isinstance(exc, torch.cuda.OutOfMemoryError)
        failure = {"error_type": type(exc).__name__, "cuda_oom": oom, "unix_time": time.time(),
                   "rank": rank, "local_rank": local_rank,
                   "allocated_bytes": torch.cuda.memory_allocated(),
                   "reserved_bytes": torch.cuda.memory_reserved(),
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        if oom:
            failure["oom_detail"] = str(exc)
        write_json(root / f"failure_rank{rank}.json", failure)
        traceback.print_exc()
        sys.stderr.flush()
        # A failed rank cannot join collective teardown while peers are still
        # reducing. Exit now so torchrun terminates peers, rather than waiting
        # the full process-group timeout before exposing the original error.
        os._exit(1)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
