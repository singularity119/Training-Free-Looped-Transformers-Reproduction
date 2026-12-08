"""Phase 13 SFA direction fitting on the historical K2 generation lifecycle."""
from contextlib import contextmanager
import random
import time

from tflt.loopscope.phase11_runtime import Phase11Runtime


BASE_SEED = 20261118
POLICIES = ("fixed_t0", "current_t")
STRENGTHS = (0.1, 0.5, 0.9, 1.0)


def question_seed(bench, identity):
    """Frame both UTF-8 names, then mix the entire integer using a private RNG."""
    value = BASE_SEED.to_bytes(4, "big")
    for field in (bench, identity):
        if not isinstance(field, str) or not field:
            raise ValueError("SFA requires a nonempty benchmark and question identity")
        data = field.encode("utf-8")
        value += len(data).to_bytes(4, "big") + data
    return random.Random(int.from_bytes(value, "big")).getrandbits(63)


def initial_direction(width, seed, device):
    """The Gaussian starts on CPU, independent of worker, device and model RNG."""
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(width, generator=generator, device="cpu", dtype=torch.float32)
    return (q / torch.linalg.vector_norm(q)).to(device=device)


class SFARuntime(Phase11Runtime):
    def __init__(self, policy, k, strength, m, bench):
        if policy not in POLICIES or type(k) is not int or k != 2:
            raise ValueError("SFA round 1 requires fixed_t0/current_t and K2")
        if type(m) is not int or m not in (1, 2):
            raise ValueError("SFA round 1 requires m=1 or m=2")
        if isinstance(strength, bool) or strength not in STRENGTHS:
            raise ValueError("SFA round 1 strength must belong to 0.1/0.5/0.9/1.0")
        super().__init__(policy, k, strength, damping_scope="full")
        self.direction_estimator = "sfa_power"
        self.m = m
        self.bench = bench
        self.fit_errors = []
        self.seed = None

    @contextmanager
    def question(self, identity, position, valid_positions, token_ids=None):
        with super().question(identity, position, valid_positions, token_ids):
            self.seed = question_seed(self.bench, identity)
            self.calls.clear()
            self.context_summaries.clear()
            self.fit_errors.clear()
            yield self

    def _fit_native_direction(self, delta, t):
        import torch

        started = time.perf_counter()
        device = delta.device
        positions = self._active["valid_positions"]
        try:
            # Build the same q0 at either timestep and for all 16 conditions.
            q = initial_direction(delta.shape[-1], self.seed, "cpu")
            stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
            if stream is not None:
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record(stream)
            with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                index = torch.tensor(positions, device=device, dtype=torch.long)
                rows = delta[0].detach().index_select(0, index).float()
                q = q.to(device=device)
                for iteration in range(1, self.m + 1):
                    q = rows.T @ (rows @ q)
                    norm = torch.linalg.vector_norm(q)
                    if not bool(torch.isfinite(norm) & (norm > 0)):
                        raise ValueError(f"zero or nonfinite power-update norm at iteration {iteration}")
                    q = q / norm
            gpu_ms = None
            if stream is not None:
                end.record(stream)
                end.synchronize()
                gpu_ms = begin.elapsed_time(end)
        except (ValueError, RuntimeError) as exc:
            failure = dict(bench=self.bench, identity=self._active["identity"], t=t,
                           policy=self.direction_policy, m=self.m, strength=self.strength,
                           device=str(device), reason=str(exc))
            self.fit_errors.append(failure)
            raise RuntimeError(f"SFA direction fit failed: {failure}") from exc
        self._directions[t] = q.detach()
        self._fit_metadata[t] = dict(
            direction_estimator=self.direction_estimator, m=self.m, seed=self.seed,
            rows=len(positions), hidden_width=delta.shape[-1], device=str(device),
            direction_gpu_event_ms=gpu_ms,
            direction_wall_ms=(time.perf_counter() - started) * 1000,
        )

    def _damp(self, delta, position, direction):
        if self._forward["kind"] == "decode":
            return super()._damp(delta, position, direction)
        import torch
        valid = torch.tensor(self._active["valid_positions"], device=delta.device)
        rows = delta[0].index_select(0, valid).float()
        with torch.autocast(device_type=delta.device.type, enabled=False):
            corrected = rows - self.strength * (rows @ direction)[:, None] * direction
        if not torch.isfinite(corrected).all():
            raise ValueError("nonfinite prefill correction")
        out = delta.clone()
        out[0].index_copy_(0, valid, corrected.to(delta.dtype))
        return out

    def _mutation(self, before, after, position):
        if self._forward["kind"] == "decode":
            return super()._mutation(before, after, position)
        import torch
        valid = self._active["valid_positions"]
        changes = (after - before).float().abs()
        outside = torch.ones(before.shape[1], dtype=torch.bool, device=before.device)
        outside[list(valid)] = False
        excluded_change = changes[0, outside].max().item() if outside.any() else 0.
        if excluded_change:
            raise ValueError("excluded prompt row changed")
        return super()._mutation(before, after, position)

    def compact_summary(self):
        """Scalar per-question telemetry suitable for the full acquisition."""
        fits = self._last_fit_metadata
        counters = {}
        for kind in ("prefill", "decode"):
            counters[kind] = [
                dict(t=t, callbacks=0, fits=0, uses=0, changed_target=0)
                for t in range(self.k)
            ]
        non_target_max_change = 0.
        for call in self.calls:
            item = counters[call["forward_kind"]][call["t"]]
            item["callbacks"] += 1
            item["fits"] += int(call["direction_fit_t"] is not None)
            item["uses"] += int(call["applied"])
            item["changed_target"] += int(call["answer_max_abs_change"] > 0)
            non_target_max_change = max(non_target_max_change, call["nonanswer_max_abs_change"])
        gpu_times = [item["direction_gpu_event_ms"] for item in fits.values()]
        return dict(prefill_scope="all_valid_non_special", decode_scope="current_token",
                    direction_estimator=self.direction_estimator, direction_policy=self.direction_policy,
                    k=self.k, m=self.m, strength=self.strength, seed=self.seed,
                    fit_metadata_by_t={str(t): dict(item) for t, item in fits.items()},
                    fit_count=sum(c["fits"] for c in counters["prefill"]),
                    decode_refits=sum(c["fits"] for c in counters["decode"]),
                    direction_gpu_event_ms=(sum(gpu_times) if gpu_times and
                                            all(v is not None for v in gpu_times) else None),
                    direction_wall_ms=sum(item["direction_wall_ms"] for item in fits.values()),
                    gpu_timing_scope="CUDA stream events: select/cast valid rows, transfer q0, power iterations",
                    wall_timing_scope="fit including CPU Gaussian, device transfer, iteration and synchronization",
                    calls_by_kind_and_t=counters, non_target_max_change=non_target_max_change,
                    prefill_position=next((c["position"] for c in self.calls
                                           if c["forward_kind"] == "prefill"), None),
                    decode_positions=sorted({c["position"] for c in self.calls
                                             if c["forward_kind"] == "decode"}),
                    fit_error_count=len(self.fit_errors), fit_errors=list(self.fit_errors),
                    bank_released=not self.directions and self._active is None,
                    cache_reset_count=self.cache_reset_count)


def make_runtime(cell, bench):
    estimator = cell.get("direction_estimator", "svd")
    if estimator == "svd":
        from tflt.loopscope.phase13_gpqa_retest import make_runtime as historical_runtime
        return historical_runtime(cell)
    if estimator != "sfa_power":
        raise ValueError(f"unknown direction estimator {estimator!r}")
    return SFARuntime(cell["policy"], cell["k"], cell["strength"], cell["m"], bench)
