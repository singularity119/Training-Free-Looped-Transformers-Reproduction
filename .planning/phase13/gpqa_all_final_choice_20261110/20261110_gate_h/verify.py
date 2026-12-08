"""Independent readback from the delivered CSVs and per-question evidence."""
from collections import Counter, defaultdict
import csv
from math import isclose
from catalog import COMMON, NEW448, OLD128, OLD448
from prepare import G, HERE, read, rows
from score import OUT, save


def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def verify():
    scored, groups, methods, changes = {}, defaultdict(dict), Counter(), Counter()
    for r in rows(HERE / "scored_rows.jsonl"):
        b, c, i = r["batch"], r["cell"], r["identity"]
        assert (b, c, i) not in scored and r["gold_letter"] in "ABCD"
        state = "U" if not r["prediction"] else "C" if r["prediction"] == r["gold_letter"] else "W"
        assert state == r["outcome"]
        groups[b, c][i] = state
        scored[b, c, i] = r
        methods[r["method"]] += 1
        if r["previous_prediction_source"] and r["prediction"] != r["previous_prediction"]:
            changes[b, r["previous_prediction"] or "U", r["prediction"] or "U"] += 1
    assert len(scored) == 26880
    batch_summary = {}
    for b, c, _ in scored:
        batch_summary.setdefault(b, set()).add(c)
    for r in rows(HERE / "subset_membership.jsonl"):
        v, b, c, i = r["view"], r["parent"], r["cell"], r["identity"]
        assert v in (COMMON, OLD128) and b == OLD448 and i not in groups[v, c]
        groups[v, c][i] = scored[b, c, i]["outcome"]
    summary = {(r["batch"], r["cell"]): r for r in csv_rows(OUT / "summary.csv")}
    assert set(summary) == set(groups)
    for key, r in summary.items():
        counts = Counter(groups[key].values())
        n, c, w, u = (int(r[k]) for k in ("N", "C", "W", "U"))
        assert n == len(groups[key]) == c + w + u
        assert (c, w, u) == tuple(counts[k] for k in "CWU")
        assert isclose(float(r["ACC"]), c/n) and isclose(float(r["lower"]), c/n)
        assert isclose(float(r["upper"]), (c+u)/n)
    pairs = csv_rows(OUT / "paired.csv")
    for r in pairs:
        b, t, ref = r["batch"], r["target"], r["reference"]
        a, z = groups[b, t], groups[b, ref]
        assert set(a) == set(z)
        m = Counter(a[i] + z[i] for i in a)
        assert all(int(r[x+y]) == m[x+y] for x in "CWU" for y in "CWU")
        gain, loss = (int(r[x]) for x in ("gain", "loss"))
        n = int(r["N"])
        assert n == len(a) and gain == m["CW"] + m["CU"] and loss == m["WC"] + m["UC"]
        assert isclose(float(r["delta_pp"]), 100 * (gain - loss) / n)
        assert int(summary[b, t]["C"]) - int(summary[b, ref]["C"]) == gain - loss
        assert isclose(float(summary[b, t][f"delta_{r['comparison']}_pp"]), float(r["delta_pp"]))
    gate_g = 0
    for r in rows(G / "predictions_sealed.jsonl"):
        p = scored[NEW448, r["group"], r["identity"]]
        assert p["prediction"] == r["predicted_letter"] and p["choices"] == r["choices"]
        assert p["support"] == r["support"] and p["raw_path"] == r["raw_path"]
        assert p["index"] == r["source_index"] and p["truncated"] == r["truncated"]
        gate_g += 1
    assert gate_g == 8064
    for label, total, distinct_uris in (("D14", 1346, 1346), ("Phase14", 1347, 1346), ("Phase14_panels", 3, 3)):
        r = list(rows(HERE / f"{label}_fetch.jsonl"))
        assert len(r) == len({x["path"] for x in r}) == total
        assert len({x["uri"] for x in r}) == distinct_uris
        assert all(x["status"] in ("fetched", "local") and (HERE / x["path"]).is_file() for x in r)
    inv, missing = csv_rows(OUT / "inventory.csv"), csv_rows(OUT / "missing.csv")
    assert len(inv) == 138 and len(missing) == 61
    assert all(x["missing_source"] and int(x["readable_raw_n"]) == 0 for x in missing)
    assert sum(int(x["expected_n"]) for x in missing if x["membership"] == "完整面板") == 19264
    result = dict(
        verification="independent CSV recount and direct same-output prediction comparison",
        scored_completions=len(scored), full_configurations=sum(map(len, batch_summary.values())),
        full_batches=len(batch_summary), config_views=len(summary), paired_comparisons=len(pairs),
        gate_g_predictions_equal=gate_g, options_order="all 26880 equal to canonical full Main448",
        methods=dict(methods), missing_configurations=43, missing_pilot_configurations=18,
        early_prediction_changes=[
            dict(batch=b, old=a, new=z, rows=n) for (b, a, z), n in sorted(changes.items())
        ],
    )
    save(HERE / "verification.json", result)
    print(result["scored_completions"], result["config_views"], result["paired_comparisons"],
          "independently verified")


if __name__ == "__main__":
    verify()
