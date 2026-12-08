"""Recount the revised rows and confirm the exact scope of prediction changes."""
from collections import Counter, defaultdict
from math import isclose

from integrate import FIRST, HERE, OUT, PHASE14, R2_OUT
from prepare import read, rows
from score import save
from verify import csv_rows


def main():
    prior = {r["id"]: r for r in rows(FIRST / "predictions_sealed.jsonl") if r["batch"] != PHASE14}
    affected = {r["original_id"]: r for r in rows(HERE / "private_review_map.jsonl")}
    observed, changed, membership = set(), set(), defaultdict(dict)
    for r in rows(HERE / "scored_rows.jsonl"):
        rid = r["id"]
        original = prior[rid]
        assert rid not in observed
        observed.add(rid)
        for key in ("batch", "cell", "identity", "choices", "index", "raw_path", "truncated"):
            assert r[key] == original[key]
        if rid in affected:
            assert r["whole_output_review_id"] == affected[rid]["id"]
            assert r["boundary_class"] == affected[rid]["classification"]
            assert r["method"] == "blind_whole_output" and original["prediction"] is None
            if r["prediction"] is not None:
                changed.add(rid)
        else:
            assert all(r[k] == v for k, v in original.items())
        predicted, gold = r["prediction"], r["gold_letter"]
        state = "U" if predicted is None else ("C" if predicted == gold else "W")
        assert state == r["outcome"]
        membership[r["batch"], r["cell"]][r["identity"]] = state
    assert observed == set(prior) and len(observed) == 25536
    changes = list(rows(HERE / "prediction_changes.jsonl"))
    assert len(changes) == len(changed) and {r["id"] for r in changes} == changed
    assert all(r["old_outcome"] == "U" and r["outcome"] in "CW" for r in changes)
    for r in rows(FIRST / "subset_membership.jsonl"):
        membership[r["view"], r["cell"]][r["identity"]] = membership[r["parent"], r["cell"]][r["identity"]]
    summary = {(r["batch"], r["cell"]): r for r in csv_rows(OUT / "summary.csv")}
    assert summary.keys() == membership.keys() and len(summary) == 69
    for key, r in summary.items():
        c = Counter(membership[key].values())
        n = len(membership[key])
        assert n == int(r["N"]) and all(c[s] == int(r[s]) for s in "CWU")
        assert isclose(float(r["ACC"]), c["C"]/n)
        assert isclose(float(r["lower"]), c["C"]/n)
        assert isclose(float(r["upper"]), (c["C"]+c["U"])/n)
        assert "区域适配" not in r["score_rule"]
    pairs = csv_rows(OUT / "paired.csv")
    for r in pairs:
        b, t, ref = r["batch"], r["target"], r["reference"]
        a, z = membership[b, t], membership[b, ref]
        assert set(a) == set(z)
        m = Counter(a[i] + z[i] for i in a)
        assert all(int(r[x+y]) == m[x+y] for x in "CWU" for y in "CWU")
        gain, loss = m["CW"]+m["CU"], m["WC"]+m["UC"]
        assert gain == int(r["gain"]) and loss == int(r["loss"])
        assert isclose(float(r["delta_pp"]), 100*(gain-loss)/len(a))
        assert int(summary[b, t]["C"]) - int(summary[b, ref]["C"]) == gain - loss
    assert len(pairs) == 101
    prior_missing = {(r["batch"], r["cell"], r["expected_n"]) for r in csv_rows(R2_OUT / "missing.csv")}
    missing = {(r["batch"], r["cell"], r["expected_n"]) for r in csv_rows(OUT / "missing.csv")}
    assert prior_missing == missing and len(missing) == 61
    counts = Counter((r["batch"], r["boundary_class"], r["outcome"]) for r in changes)
    join = read(HERE / "gold_join.json")
    assert join["predictions_sealed_utc"] < join["gold_access_started_utc"]
    save(HERE / "verification.json", dict(
        scoped_predictions=len(observed), affected=len(affected), changed=len(changed),
        unchanged_predictions=len(observed)-len(changed), summary_rows=len(summary),
        pair_rows=len(pairs), missing_rows=len(missing),
        changes=[dict(batch=b, boundary=k, outcome=s, n=n) for (b, k, s), n in sorted(counts.items())],
        gold_after_seal=True,
    ))
    print(f"{len(observed)} predictions, {len(changed)} changes, {len(summary)} results, {len(pairs)} pairs verified")


if __name__ == "__main__":
    main()
