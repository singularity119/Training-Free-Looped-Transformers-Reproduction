"""Outcome-blind hierarchical macro bootstrap for Phase 13-2 Gate D.

Only the calibration membership and the indexed C scalar records are inputs.
Every channel in an aggregate call uses exactly the same identity draws.
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np

GROUPS = ("native_eager", "fused_eager", "native_sdpa", "fused_sdpa")
POSITIONS = ("P0", "Panswer")


def load_inputs(repo):
    """Return scalar-only data and membership/coverage metadata."""
    root = Path(repo) / ".planning/phase13_2"
    membership = {}
    for line in (root / "gate_a/data/membership_v2_logiqa256/calibration.jsonl").read_text().splitlines():
        row = json.loads(line)
        identity = row["identity"]
        if identity in membership:
            raise ValueError("duplicate calibration identity")
        membership[identity] = {key: row[key] for key in ("benchmark", "stratum")}
    data = {group: {position: {} for position in POSITIONS} for group in GROUPS}
    seen = {group: set() for group in GROUPS}
    missing = {group: Counter() for group in GROUPS}
    for line in (root / "gate_c/final/RECORD_INDEX.jsonl").read_text().splitlines():
        entry = json.loads(line)
        group, identity = entry["group"], entry["identity"]
        if identity not in membership or identity in seen[group]:
            raise ValueError("record membership or uniqueness failure")
        seen[group].add(identity)
        record = json.loads(Path(entry["path"]).read_text())
        if record["identity"] != identity or record.get("target_gold_loaded") is not False:
            raise ValueError("record identity or gold isolation failure")
        if any(record[key] != membership[identity][key] for key in ("benchmark", "stratum")):
            raise ValueError("record stratum mismatch")
        for position, field in (("P0", "p0"), ("Panswer", "panswer")):
            values = record[field]
            if values is None:
                if position == "P0" or entry["panswer_status"] == "ok":
                    raise ValueError("unexpected scalar missingness")
                missing[group][entry["panswer_status"]] += 1
                continue
            array = np.asarray([values["entropy"], values["kl_to_final"]], dtype=np.float64)
            if array.shape != (2, 33) or not np.isfinite(array).all():
                raise ValueError("invalid H/KL scalar shape or value")
            data[group][position][identity] = array
    if len(membership) != 366 or any(ids != set(membership) for ids in seen.values()):
        raise ValueError("four-group calibration membership does not close")
    fixed_strata = {}
    for values in membership.values():
        fixed_strata.setdefault(values["benchmark"], set()).add(values["stratum"])
    fixed_strata = {bench: sorted(strata) for bench, strata in sorted(fixed_strata.items())}
    coverage = {}
    for group in GROUPS:
        coverage[group] = {
            "P0": len(data[group]["P0"]), "Panswer": len(data[group]["Panswer"]),
            "missing_reasons": dict(missing[group]),
            "by_benchmark": {
                bench: {pos: sum(membership[i]["benchmark"] == bench for i in data[group][pos]) for pos in POSITIONS}
                for bench in fixed_strata
            },
        }
    return data, {"membership": membership, "fixed_strata": fixed_strata, "coverage": coverage}


def _mean_axis0(arrays):
    """binary64 fsum at each scalar, including the hierarchy levels."""
    arrays = np.asarray(arrays, dtype=np.float64)
    n = len(arrays)
    flat = arrays.reshape(n, -1)
    return np.asarray([math.fsum(column) / n for column in flat.T]).reshape(arrays.shape[1:])


def aggregate(data, meta, identities, channels=None, replicates=2000, seed=20261116):
    """Compute four benchmark and combined curves for a shared identity set.

    channels is an iterable of (group, position); omitted means all 8. Returns
    benchmark keys plus ``combined``. Each estimable entry has ``channels``
    keyed by ``group/position``, containing point (2,33) and bootstrap (R,2,33).
    Empty fixed strata make the relevant benchmark and combined unestimable.
    The PRNG traversal is replicate, canonical (benchmark,stratum), draw.
    """
    identities = set(identities)
    membership, fixed = meta["membership"], meta["fixed_strata"]
    if not identities <= set(membership):
        raise ValueError("unknown selected identity")
    channels = list(channels if channels is not None else ((g, p) for g in GROUPS for p in POSITIONS))
    for group, position in channels:
        if not identities <= data[group][position].keys():
            raise ValueError(f"missing scalar in selected channel {group}/{position}")
    strata = {(bench, stratum): sorted(i for i in identities if membership[i] == {"benchmark": bench, "stratum": stratum})
              for bench, values in fixed.items() for stratum in values}
    draws = {key: [] for key, ids in strata.items() if ids}
    rng = random.Random(seed)
    for _ in range(replicates):
        for key, ids in strata.items():
            if ids:
                draws[key].append([rng.randrange(len(ids)) for _ in ids])
    stratum_curves = {}
    for key, ids in strata.items():
        if not ids:
            continue
        stratum_curves[key] = {}
        for group, position in channels:
            values = np.asarray([data[group][position][i] for i in ids])
            columns = values.reshape(len(ids), 66).T.tolist()
            boot = np.asarray([
                [math.fsum(map(column.__getitem__, draw)) / len(ids) for draw in draws[key]]
                for column in columns
            ]).T.reshape(replicates, 2, 33)
            stratum_curves[key][f"{group}/{position}"] = {"point": _mean_axis0(values), "bootstrap": boot}
    results = {}
    for bench, values in fixed.items():
        absent = [stratum for stratum in values if not strata[bench, stratum]]
        result = {"estimable": not absent, "missing_strata": absent,
                  "n": sum(len(strata[bench, s]) for s in values),
                  "stratum_counts": {s: len(strata[bench, s]) for s in values}, "channels": {}}
        if not absent:
            for group, position in channels:
                channel = f"{group}/{position}"
                result["channels"][channel] = {
                    kind: _mean_axis0([stratum_curves[bench, s][channel][kind] for s in values])
                    for kind in ("point", "bootstrap")
                }
        results[bench] = result
    absent = [bench for bench in fixed if not results[bench]["estimable"]]
    combined = {"estimable": not absent, "missing_strata": [f"{b}/{s}" for b in absent for s in results[b]["missing_strata"]],
                "n": len(identities), "channels": {}}
    if not absent:
        for group, position in channels:
            channel = f"{group}/{position}"
            combined["channels"][channel] = {
                kind: _mean_axis0([results[b]["channels"][channel][kind] for b in fixed])
                for kind in ("point", "bootstrap")
            }
    results["combined"] = combined
    return results
