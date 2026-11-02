"""Descriptive diagnostics from Phase 13 sealed raw pointers; no answer scoring."""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median


ARMS = ("Native", "LoopK2", "C2", "A", "B", "B-MN")
PREFILL_FIELDS = (
    "s1", "s2", "gap", "relative_gap", "top1_energy_fraction",
    "norm_before", "norm_after", "update_norm", "projection_energy",
    "euler_update_norm", "lambda_effective", "tau", "active_rank",
    "counterfactual_B_norm_fp32", "matched_norm_fp32",
)


def _stats(values):
    values = list(values)
    valid = [float(v) for v in values if v is not None]
    if any(not math.isfinite(v) for v in valid):
        raise ValueError("nonfinite recorded diagnostic")
    return {"n": len(values), "valid": len(valid), "null": len(values)-len(valid),
            "mean": mean(valid) if valid else None,
            "median": median(valid) if valid else None,
            "min": min(valid) if valid else None,
            "max": max(valid) if valid else None}


def _spectrum(values):
    if not values or values[0] <= 0:
        return dict.fromkeys(("s1", "s2", "gap", "relative_gap", "top1_energy_fraction"))
    s1, s2 = values[0], values[1] if len(values) > 1 else 0.0
    return {"s1": s1, "s2": s2, "gap": s1-s2,
            "relative_gap": (s1-s2)/s1,
            "top1_energy_fraction": 1/math.fsum((v/s1)**2 for v in values)}


def _direction(detail):
    angles = detail["head_principal_angles_radians"]
    return {"top1_abs_cos": detail["top1_abs_cos"],
            "head_rank": detail["head_rank"],
            "max_head_angle_radians": max(angles) if angles else None,
            "head_principal_angles_radians": angles,
            "direction_status": detail["direction_status"],
            "subspace_status": detail["subspace_status"]}


def _group(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    return [(dict(zip(keys, key)), values) for key, values in sorted(grouped.items())]


def _summarize(rows, keys, fields):
    return [{**key, "records": len(group),
             "metrics": {field: _stats(r.get(field) for r in group) for field in fields}}
            for key, group in _group(rows, keys)]


def analyze_diagnostics(sealed_rows):
    """Read only exact raw pointers; return summaries plus traceable long rows.

    Full prefill is question-weighted at each t. Decode means are callback-
    weighted from recorded sums. Detailed spectra/cross-step are the balanced
    48-question diagnostic panel, never an estimate with the 640-panel weights.
    """
    prefill, decode, detail, cross, resources = [], [], [], [], []
    native_count = 0
    for sealed in sealed_rows:
        path = Path(sealed["raw_record"])
        raw = json.loads(path.read_text())
        for field in ("identity", "panel_index", "stratum", "cell_key"):
            if raw[field] != sealed[field]:
                raise ValueError(f"raw pointer identity mismatch: {path}: {field}")
        base = {k: raw[k] for k in ("identity", "panel_index", "stratum", "cell_key")}
        base["raw_record"] = str(path)
        resources.append({**base, **{k: raw[k] for k in (
            "generated_token_count", "prompt_token_length", "truncated",
            "elapsed_seconds", "peak_allocated_bytes", "peak_reserved_bytes")}})
        diagnostic = raw["diagnostics"]
        if raw["cell_key"] == "Native":
            if diagnostic["status"] != "NOT_APPLICABLE_NATIVE_NO_LOOP":
                raise ValueError("unexpected Native diagnostic status")
            native_count += 1
            continue
        if [p["t"] for p in diagnostic["prefill"]] != [0, 1]:
            raise ValueError("missing ordered prefill diagnostics")
        for p in diagnostic["prefill"]:
            prefill.append({**base, "t": p["t"],
                            **{k: p.get(k) for k in PREFILL_FIELDS}})
            if "detail" in p:
                d = p["detail"]
                before = _spectrum(d["spectrum_before"])
                after = _spectrum(d["spectrum_after_actual_row_cast"])
                row = {**base, "t": p["t"], **_direction(d)}
                for k in before:
                    row[k+"_before"] = before[k]
                    row[k+"_after"] = after[k]
                    row[k+"_change"] = after[k]-before[k] if before[k] is not None and after[k] is not None else None
                detail.append(row)
        for t, d in diagnostic["decode"].items():
            decode.append({**base, "t": int(t), "count": d["count"],
                           "sums": d["sums"], "maxima": d["maxima"]})
        if "cross_step_t0_t1" in diagnostic:
            d = diagnostic["cross_step_t0_t1"]
            cross.append({**base, "comparison": d["comparison"],
                          "t0_active_rank_gamma1": d["t0_active_rank_gamma1"],
                          "t1_active_rank_gamma1": d["t1_active_rank_gamma1"], **_direction(d)})
    spectral_fields = [k+suffix for k in ("s1", "s2", "gap", "relative_gap", "top1_energy_fraction")
                       for suffix in ("_before", "_after", "_change")]
    direction_fields = ("top1_abs_cos", "max_head_angle_radians", "head_rank")
    summaries = {}
    for scope, group_keys in (("by_arm", ("cell_key",)), ("by_arm_stratum", ("cell_key", "stratum"))):
        pf = _summarize(prefill, (*group_keys, "t"), PREFILL_FIELDS)
        for summary, (_, group) in zip(pf, _group(prefill, (*group_keys, "t"))):
            summary["active_rank_distribution"] = dict(Counter(str(r["active_rank"]) for r in group))
            summary["lambda_at_half_count"] = sum(r["lambda_effective"] == .5 for r in group)
        dec = []
        for key, group in _group(decode, (*group_keys, "t")):
            count = sum(r["count"] for r in group)
            fields = sorted(set().union(*(r["sums"] for r in group)))
            dec.append({**key, "questions": len(group), "callback_count": count,
                        "callback_weighted_mean": {k: math.fsum(r["sums"][k] for r in group)/count if count else None for k in fields},
                        "callback_maximum": {k: max(r["maxima"][k] for r in group) for k in fields}})
        cs = _summarize(cross, group_keys, (*direction_fields, "t0_active_rank_gamma1", "t1_active_rank_gamma1"))
        for summary, (_, group) in zip(cs, _group(cross, group_keys)):
            for k in ("direction_status", "subspace_status", "t0_active_rank_gamma1", "t1_active_rank_gamma1"):
                summary[k+"_counts"] = dict(Counter(str(r[k]) for r in group))
        res = []
        for key, group in _group(resources, group_keys):
            res.append({**key, "records": len(group),
                        "generated_tokens": sum(r["generated_token_count"] for r in group),
                        "prompt_tokens": sum(r["prompt_token_length"] for r in group),
                        "truncated": sum(r["truncated"] for r in group),
                        "worker_elapsed_seconds_sum": math.fsum(r["elapsed_seconds"] for r in group),
                        "max_worker_peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in group),
                        "max_worker_peak_reserved_bytes": max(r["peak_reserved_bytes"] for r in group)})
        summaries[scope] = {"prefill": pf, "decode": dec, "resources": res,
                            "detailed_actual_spectrum": _summarize(detail, (*group_keys, "t"), (*spectral_fields, *direction_fields)),
                            "cross_step": cs}
    return {"schema": "loopscope.phase13.diagnostics_analysis.v1",
            "scope": {"native_not_applicable": native_count, "prefill_rows": len(prefill),
                      "decode_aggregate_rows": len(decode), "detailed_spectrum_rows": len(detail), "cross_step_rows": len(cross)},
            "interpretation": ["prefill means: question-weighted within t",
                "decode means: callback-weighted; callbacks are not independent samples",
                "detailed panel: 8 per stratum; pooled values do not carry the full 640-panel weights",
                "cross-step: own unmodified residuals, head rank fixed at t0 gamma1 rank",
                "local actual spectra: only the target row is modified and cast",
                "worker elapsed sums are not GPU-hours; worker peaks are not whole-card telemetry",
                "B-MN matches its own counterfactual B norm, not the B arm trajectory"],
            **summaries, "long_rows": {"prefill": prefill, "decode": decode, "detail": detail,
                                       "cross_step": cross, "resources": resources}}
