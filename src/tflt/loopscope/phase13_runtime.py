"""Local row filters, per-question prefill banks, bounded decode diagnostics."""
from contextlib import contextmanager, nullcontext
import math

from .phase11_runtime import Phase11Runtime


def spectral_weights(values, gamma=1.0, lambda0=0.5):
    """Full-spectrum threshold using scale-normalized accurate cumulative sums."""
    s = [float(x) for x in values]
    if not s or any(not math.isfinite(x) or x < 0 for x in s):
        raise ValueError("finite nonnegative spectrum required")
    if s != sorted(s, reverse=True) or not math.isfinite(gamma) or gamma < 0:
        raise ValueError("descending spectrum and nonnegative gamma required")
    if not 0 <= lambda0 <= 1:
        raise ValueError("invalid lambda")
    if s[0] == 0:
        return 0.0, 0.0, [0.0] * len(s)
    effective = min(lambda0, max(0.0, 1.0 - (s[1] if len(s) > 1 else 0) / s[0]))
    if gamma == 0:
        return effective, s[0], [0.0] * len(s)
    scaled = [x / s[0] for x in s]
    for k in range(1, len(s) + 1):
        tau = math.fsum(scaled[:k]) / (gamma + k)
        if k == len(s) or tau >= scaled[k]:
            break
    return effective, tau * s[0], [max(0.0, 1 - tau / x) if x > 0 else 0.0 for x in scaled]


def fit_spectrum(rows):
    import torch
    matrix = rows.float()
    if matrix.ndim != 2 or min(matrix.shape) < 1 or not bool(torch.isfinite(matrix).all()):
        raise ValueError("nonempty finite residual matrix required")
    kwargs = {"driver": "gesvd"} if matrix.device.type == "cuda" else {}
    _, s, vh = torch.linalg.svd(matrix, full_matrices=False, **kwargs)
    if not bool(torch.isfinite(s).all()) or not bool(torch.isfinite(vh).all()):
        raise ValueError("nonfinite SVD")
    return s.detach(), vh.detach()


def apply_filter(target, basis, coefficients, matched_norm=False):
    import torch
    raw = target.float()
    if not bool(torch.isfinite(raw).all()):
        raise ValueError("nonfinite target residual")
    projected = basis @ raw
    filtered = raw - basis.T @ (coefficients * projected)
    norm = torch.linalg.vector_norm(raw)
    if matched_norm:
        filtered = raw * (torch.linalg.vector_norm(filtered) / norm) if float(norm) else raw.clone()
    if not bool(torch.isfinite(filtered).all()):
        raise ValueError("nonfinite filtered residual")
    return filtered


def spectrum_metadata(s):
    values = s.tolist()
    scale = values[0]
    energy = math.fsum((v / scale) ** 2 for v in values) if scale else 0
    second = values[1] if len(values) > 1 else 0.0
    return {"s1": scale, "s2": second, "gap": scale - second,
            "relative_gap": (scale - second) / scale if scale else None,
            "top1_energy_fraction": 1 / energy if energy else None}


def detailed_change(before_s, before_v, after_rows, rank):
    """Compare actual locally modified matrix; ties have no invented direction."""
    after_s, after_v = fit_spectrum(after_rows)
    return {"spectrum_before": before_s.tolist(), "spectrum_after_actual_row_cast": after_s.tolist(),
            **direction_comparison(before_s, before_v, after_s, after_v, rank)}


def direction_comparison(before_s, before_v, after_s, after_v, rank):
    """Scalar comparison at a fixed diagnostic rank, with undefined tie boundaries."""
    import torch
    a, b = before_s.tolist(), after_s.tolist()
    eps = 32 * torch.finfo(torch.float32).eps

    def separated(values, r):
        return (r > 0 and r <= len(values) and values[r-1] > eps * values[0]
                and (r == len(values) or values[r-1] - values[r] > eps * values[0]))

    top_ok = separated(a, 1) and separated(b, 1)
    subspace_ok = separated(a, rank) and separated(b, rank)
    angles = None
    if subspace_ok:
        cosines = torch.linalg.svdvals(before_v[:rank] @ after_v[:rank].T).clamp(0, 1)
        angles = torch.acos(cosines).tolist()
    return {"top1_abs_cos": float(torch.abs(torch.dot(before_v[0], after_v[0]))) if top_ok else None,
            "head_rank": rank, "head_principal_angles_radians": angles,
            "direction_status": "defined" if top_ok else "ill_defined_zero_or_near_tie",
            "subspace_status": "defined" if subspace_ok else "ill_defined_boundary_or_zero"}


class Phase13Runtime:
    """Batch-one K2 current-t callback; no fitting on decode, no vector logging."""
    def __init__(self, arm, detailed=False):
        if arm not in ("LoopK2", "C2", "A", "B", "B-MN"):
            raise ValueError("unknown Phase13 loop arm")
        self.arm, self.detailed, self.k = arm, bool(detailed), 2
        self.legacy = Phase11Runtime("current_t", 2, 0.5) if arm == "C2" else None
        self.bank = {}
        self.active = None
        self.forward = None
        self.prefill_complete = False
        self._summary = {}
        self._t0_spectrum = None

    @contextmanager
    def question(self, identity, position, valid_positions, token_ids=None):
        positions = tuple(valid_positions)
        if self.active is not None or not positions or positions != tuple(sorted(set(positions))):
            raise ValueError("one question with sorted unique valid positions required")
        if any(type(p) is not int or p < 0 for p in positions) or position != positions[-1]:
            raise ValueError("target must be last valid position")
        if token_ids is not None and position >= len(token_ids):
            raise ValueError("position outside tokens")
        self.active = {"identity": identity, "position": position, "positions": positions}
        self.bank = {}
        self.prefill_complete = False
        self._t0_spectrum = None
        self._summary = {"arm": self.arm, "identity": identity, "prefill": [],
                         "decode": {}, "fit_count": 0, "forward_counts": {"prefill": 0, "decode": 0}}
        manager = self.legacy.question(identity, position, positions, token_ids) if self.legacy else nullcontext()
        try:
            with manager:
                yield self
                if not self.prefill_complete:
                    raise RuntimeError("missing K2 prefill")
        finally:
            self.bank = {}
            self._t0_spectrum = None
            self.active = self.forward = None
            self.prefill_complete = False

    @contextmanager
    def forward_context(self, kind, sequence_length):
        if self.active is None or self.forward is not None:
            raise RuntimeError("forward requires one active question")
        if kind == "prefill":
            if self.prefill_complete or sequence_length <= self.active["position"]:
                raise RuntimeError("invalid/repeated prefill")
        elif kind != "decode" or sequence_length != 1 or not self.prefill_complete:
            raise RuntimeError("decode requires frozen bank and one token")
        self.forward = {"kind": kind, "length": sequence_length, "next_t": 0}
        manager = self.legacy.forward_context(kind, sequence_length) if self.legacy else nullcontext()
        try:
            with manager:
                yield self
                if self.forward["next_t"] != 2:
                    raise RuntimeError("missing ordered K2 callbacks")
            self._summary["forward_counts"][kind] += 1
            if kind == "prefill":
                self.prefill_complete = True
        finally:
            self.forward = None
            # Original C2 operator/lifecycle stays intact; only discard its logs.
            if self.legacy:
                self.legacy.calls.clear()
                self.legacy.context_summaries.clear()

    def __call__(self, delta, t):
        import torch
        if self.active is None or self.forward is None or t != self.forward["next_t"] or t >= 2:
            raise RuntimeError("ordered t0/t1 callbacks required")
        if delta.ndim != 3 or delta.shape[:2] != (1, self.forward["length"]):
            raise ValueError("batch-one residual shape differs from forward")
        if not bool(torch.isfinite(delta).all()):
            raise ValueError("nonfinite residual")
        prefill = self.forward["kind"] == "prefill"
        position = self.active["position"] if prefill else 0
        if prefill:
            index = torch.tensor(self.active["positions"], device=delta.device)
            rows = delta[0].index_select(0, index)
            s, vh = fit_spectrum(rows)
            effective, tau, weights = spectral_weights(s.tolist())
            if self.detailed:
                active_rank = sum(w > 0 for w in weights)
                if t == 0:
                    self._t0_spectrum = (s, vh, active_rank)
                else:
                    s0, v0, rank0 = self._t0_spectrum
                    self._summary["cross_step_t0_t1"] = {
                        "comparison": "own_unmodified_prefill_residuals",
                        "t0_active_rank_gamma1": rank0,
                        "t1_active_rank_gamma1": active_rank,
                        **direction_comparison(s0, v0, s, vh, rank0)}
                    self._t0_spectrum = None
            if self.arm == "A":
                basis, coeff = vh[:1], [effective]
            elif self.arm in ("B", "B-MN"):
                mask = torch.tensor(weights, device=delta.device) > 0
                basis, coeff = vh[mask], [w for w in weights if w > 0]
            elif self.arm == "C2":
                basis, coeff = vh[:1], [0.5]
            else:
                basis, coeff = vh[:0], []
            self.bank[t] = (basis, torch.tensor(coeff, device=delta.device, dtype=torch.float32))
            self._summary["fit_count"] += 1
        basis, coefficients = self.bank[t]
        raw = delta[0, position].float()
        if self.legacy:
            result = self.legacy(delta, t)
        elif self.arm == "LoopK2":
            result = delta
        else:
            updated = apply_filter(raw, basis, coefficients, self.arm == "B-MN")
            result = delta.clone()
            result[0, position] = updated.to(delta.dtype)
        after = result[0, position].float()
        norm_before, norm_after = float(torch.linalg.vector_norm(raw)), float(torch.linalg.vector_norm(after))
        change = float(torch.linalg.vector_norm(after - raw))
        projection = float(torch.sum((basis @ raw).square()))
        scalars = {"norm_before": norm_before, "norm_after": norm_after,
                   "update_norm": change, "projection_energy": projection,
                   "euler_update_norm": 0.5 * norm_after}
        if self.arm == "B-MN":
            scalars["counterfactual_B_norm_fp32"] = float(torch.linalg.vector_norm(
                apply_filter(raw, basis, coefficients)))
            scalars["matched_norm_fp32"] = float(torch.linalg.vector_norm(updated))
        if prefill:
            entry = {"t": t, "position": position, "valid_token_count": len(self.active["positions"]),
                     **spectrum_metadata(s), **scalars,
                     "lambda_effective": effective if self.arm == "A" else None,
                     "tau": tau if self.arm in ("B", "B-MN") else None,
                     "active_rank": len(coeff) if self.arm in ("B", "B-MN") else None,
                     "fit_from_own_current_residual": True}
            if self.detailed:
                rank = len(coeff) if self.arm in ("B", "B-MN") else 1
                entry["detail"] = detailed_change(s, vh, result[0].index_select(0, index), rank)
            self._summary["prefill"].append(entry)
        else:
            aggregate = self._summary["decode"].setdefault(str(t), {"count": 0, "sums": {}, "maxima": {}})
            aggregate["count"] += 1
            for name, value in scalars.items():
                aggregate["sums"][name] = aggregate["sums"].get(name, 0.0) + value
                aggregate["maxima"][name] = max(aggregate["maxima"].get(name, 0.0), value)
        self.forward["next_t"] += 1
        return result

    def summary(self):
        return dict(self._summary, decode_refits=0, bank_released=not self.bank,
                    legacy_c2_additional_prefill_fits=2 if self.legacy else 0,
                    diagnostic_scope="loop_residual_only")
