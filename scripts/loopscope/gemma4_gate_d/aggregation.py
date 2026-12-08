"""Frozen E4B calibration scalar aggregation; no model or outcome access."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np

REPLICATES = 2000
SEED = 20261116
BOUNDARIES = 43


def _mean(arrays):
    values = np.asarray(arrays, dtype=np.float64)
    count = len(values)
    if not count:
        raise ValueError("empty fixed stratum; cannot estimate or reweight")
    return np.asarray([
        math.fsum(column) / count for column in values.reshape(count, -1).T
    ]).reshape(values.shape[1:])


def _aggregate(membership, data, replicates=REPLICATES, seed=SEED, positions=("P0", "Panswer")):
    strata = {}
    for identity in sorted(membership):
        row = membership[identity]
        strata.setdefault((row["benchmark"], row["stratum"]), []).append(identity)
    strata = dict(sorted(strata.items()))
    rng = random.Random(seed)
    draws = {key: [] for key in strata}
    for _ in range(replicates):
        for key, ids in strata.items():
            draws[key].append([rng.randrange(len(ids)) for _ in ids])
    curves = {}
    for key, ids in strata.items():
        curves[key] = {}
        for position in positions:
            values = np.asarray([data[i][position] for i in ids], dtype=np.float64)
            flat = values.reshape(len(ids), -1).T.tolist()
            bootstrap = np.asarray([
                [math.fsum(map(column.__getitem__, draw)) / len(ids) for draw in draws[key]]
                for column in flat
            ]).T.reshape((replicates,) + values.shape[1:])
            curves[key][position] = {"point": _mean(values), "bootstrap": bootstrap}
    result = {}
    benchmarks = sorted({key[0] for key in strata})
    for benchmark in benchmarks:
        keys = [key for key in strata if key[0] == benchmark]
        result[benchmark] = {"n": sum(len(strata[key]) for key in keys)}
        for position in positions:
            result[benchmark][position] = {
                kind: _mean([curves[key][position][kind] for key in keys])
                for kind in ("point", "bootstrap")
            }
    result["combined"] = {"n": len(membership)}
    for position in positions:
        result["combined"][position] = {
            kind: _mean([result[bench][position][kind] for bench in benchmarks])
            for kind in ("point", "bootstrap")
        }
    return result


def aggregate(repo):
    """Return four benches + combined; jointly resample P0/Panswer H/KL.

    Each entry contains n, P0 and Panswer; the two positions contain numpy
    point (2,43) and bootstrap (2000,2,43) arrays. Fixed hierarchy is equal
    MMLU domain / BBH task weight, equal GPQA / LogiQA question weight, then
    one quarter per benchmark. All means use binary64 math.fsum.
    """
    root = Path(repo) / ".planning/phase13_2"
    manifest = root / "gate_a/data/membership_v2_logiqa256/calibration.jsonl"
    coverage_path = root / "gemma4_extension/gate_c/e4b/attempt02/coverage.json"
    coverage = json.loads(coverage_path.read_text())
    if (coverage["status"] != "READBACK_COMPLETE" or coverage["model"] != "e4b"
            or coverage["boundary_count"] != BOUNDARIES
            or any(coverage[k] != 366 for k in ("expected", "p0", "panswer"))):
        raise ValueError("E4B complete dual-position coverage required")
    if Path(coverage["calibration"]).resolve() != manifest.resolve():
        raise ValueError("calibration manifest differs from frozen input")
    membership = {}
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        identity = row["identity"]
        if identity in membership:
            raise ValueError("duplicate frozen identity")
        membership[identity] = {k: row[k] for k in ("benchmark", "stratum")}
    expected = sorted(membership)
    if len(expected) != 366 or coverage["ordered_identities"] != expected:
        raise ValueError("ordered membership does not close")
    if sorted(coverage["common_p0_panswer_identities"]) != expected:
        raise ValueError("both positions must cover the full frozen membership")
    paths = coverage["ordered_record_paths"]
    if len(paths) != len(expected):
        raise ValueError("record count differs from frozen membership")
    data = {}
    for identity, path in zip(expected, paths):
        record = json.loads(Path(path).read_text())
        if record["identity"] != identity or record["model"] != "e4b":
            raise ValueError("ordered record identity/model mismatch")
        if record.get("target_gold_loaded") is not False:
            raise ValueError("gold isolation failed")
        if any(record[k] != membership[identity][k] for k in ("benchmark", "stratum")):
            raise ValueError("record stratum differs from frozen membership")
        data[identity] = {}
        for position, field in (("P0", "p0"), ("Panswer", "panswer")):
            values = record[field]
            if values is None:
                raise ValueError("missing scalar on complete-coverage path")
            array = np.asarray([values["entropy"], values["kl_to_final"]], dtype=np.float64)
            if array.shape != (2, BOUNDARIES) or not np.isfinite(array).all():
                raise ValueError("invalid full-vocabulary H/KL scalars")
            data[identity][position] = array
    sizes = {}
    for row in membership.values():
        sizes.setdefault(row["benchmark"], set()).add(row["stratum"])
    if {key: len(value) for key, value in sizes.items()} != {
            "mmlu_pro": 14, "bbh": 4, "gpqa_main": 1, "logiqa2": 1}:
        raise ValueError("fixed hierarchy differs from contract")
    return _aggregate(membership, data)
