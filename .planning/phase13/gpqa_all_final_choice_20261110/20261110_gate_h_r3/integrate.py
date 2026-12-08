"""Seal the full-scope predictions and score the post-seal whole-text revision."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FIRST = HERE.parent / "20261110_gate_h"
sys.path.insert(0, str(FIRST))
from catalog import NEW448, PHASE14
from prepare import read, rows, write
from score import OUT as INITIAL_OUT, csv_write, gold_maps, now, save, tables
from verify import csv_rows
from prepare_review import THINKING_BATCHES


R2_OUT = INITIAL_OUT / "phase11_phase13_r2"
OUT = INITIAL_OUT / "phase11_phase13_r3"


def decisions():
    mapping = {r["id"]: r for r in rows(HERE / "private_review_map.jsonl")}
    combined = {}
    for part in (1, 2, 3):
        blind = {r["id"]: r for r in rows(HERE / f"blind_{part}.jsonl")}
        path = HERE / f"review_{part}.jsonl"
        review = list(rows(path))
        assert len(review) == len(blind) == len({r["id"] for r in review}) == 163
        assert {r["id"] for r in review} == set(blind)
        for r in review:
            i = r["id"]
            text = blind[i]["completion"]
            start, end = r["support_start"], r["support_end"]
            assert 0 <= start < end <= len(text) and text[start:end] == r["support"]
            assert r["prediction"] in (*"ABCD", None) and r["reason"]
            assert i not in combined
            combined[i] = dict(r, source=f"{path}#{i}")
    path = HERE / "integrator_overrides.jsonl"
    for r in rows(path):
        i = r["id"]
        assert combined[i]["prediction"] == r["first_review_prediction"] and r["prediction"] is None
        combined[i] = dict(r, source=f"{path}#{i}", first_review_source=combined[i]["source"])
    for r in rows(HERE / "review_reused.jsonl"):
        i = r["id"]
        assert i not in combined
        combined[i] = r
    assert set(combined) == set(mapping) and len(combined) == 601
    return {mapping[i]["original_id"]: (mapping[i], r) for i, r in combined.items()}


def seal():
    reviews = decisions()
    result, affected, keys = [], [], set()
    for original in rows(FIRST / "predictions_sealed.jsonl"):
        if original["batch"] == PHASE14:
            continue
        key = original["batch"], original["cell"], original["identity"]
        assert key not in keys
        keys.add(key)
        entry = reviews.pop(original["id"], None)
        if entry is None:
            assert original["batch"] not in THINKING_BATCHES or original["prediction"] in tuple("ABCD")
            result.append(original)
            continue
        mapping, review = entry
        assert original["prediction"] is None and tuple(mapping[k] for k in ("batch", "cell", "identity")) == key
        pred = review["prediction"]
        updated = dict(
            original, prediction=pred, reason=review["reason"], support=review["support"],
            support_start=review["support_start"], support_end=review["support_end"],
            method="blind_whole_output", review_source=review["source"],
            whole_output_review_id=review["id"], boundary_class=mapping["classification"],
            former_region_reason=original["reason"], first_review_source=review.get("first_review_source"),
        )
        result.append(updated)
        affected.append(updated)
    assert not reviews and len(result) == len(keys) == 25536 and len(affected) == 601
    path = HERE / "predictions_sealed.jsonl"
    write(path, result)
    assert list(rows(path)) == result
    write(HERE / "affected_predictions_sealed.jsonl", affected)
    save(HERE / "seal.json", dict(
        timestamp_utc=now(), rule_path=str(HERE / "RULES.md"), sealed_predictions=len(result),
        affected=len(affected), changed=sum(r["prediction"] is not None for r in affected),
        gold_read=False, retained_unaffected_predictions=len(result)-len(affected),
    ))


def attach_gold():
    seal = read(HERE / "seal.json")
    predictions = list(rows(HERE / "predictions_sealed.jsonl"))
    assert len(predictions) == seal["sealed_predictions"] and seal["gold_read"] is False
    started = now()
    assert started >= seal["timestamp_utc"]
    maps, sources = gold_maps()
    grouped, scored, changes = defaultdict(dict), [], []
    for p in predictions:
        b, c, i = (p[k] for k in ("batch", "cell", "identity"))
        gold = maps[b][i]
        outcome = "U" if p["prediction"] is None else "C" if p["prediction"] == gold else "W"
        row = dict(p, gold_letter=gold, outcome=outcome, gold_source=str(sources[b]))
        assert i not in grouped[b, c]
        grouped[b, c][i] = outcome
        scored.append(row)
        if "whole_output_review_id" in p and p["prediction"] is not None:
            changes.append(dict(row, old_prediction=None, old_outcome="U"))
    assert len(changes) == seal["changed"]
    for item in rows(FIRST / "subset_membership.jsonl"):
        v, b, c, i = (item[k] for k in ("view", "parent", "cell", "identity"))
        assert i not in grouped[v, c]
        grouped[v, c][i] = grouped[b, c][i]
    write(HERE / "scored_rows.jsonl", scored)
    write(HERE / "prediction_changes.jsonl", changes)
    save(HERE / "gold_join.json", dict(
        gold_access_started_utc=started, predictions_sealed_utc=seal["timestamp_utc"],
        gold_sources={k: str(v) for k, v in sources.items() if k != PHASE14},
        full448_shuffle_replayed=True, prediction_changes=len(changes),
    ))
    return grouped, scored, changes


def output():
    grouped, scored, changes = attach_gold()
    inv, summary, pairs, members = tables(grouped, scored, include_phase14=False)
    assert len(inv) == 135 and len(summary) == 69 and len(pairs) == 101
    lookup = {(r["batch"], r["cell"]): r for r in summary}
    amended = Counter((r["batch"], r["cell"], r["boundary_class"], r["outcome"])
                      for r in scored if "whole_output_review_id" in r)
    for row in [*inv, *summary]:
        b, c = row["batch"], row["cell"]
        row["score_rule"] = ("明确最终选择 v1（Gate G 封存）" if b == NEW448 else "明确最终选择 v1") if (b, c) in lookup else ""
        row["whole_text_rechecked_n"] = sum(n for (bb, cc, _, _), n in amended.items() if (bb, cc) == (b, c))
    for p in pairs:
        b = p["batch"]
        p["target_configuration"] = lookup[b, p["target"]]["configuration"]
        p["reference_configuration"] = lookup[b, p["reference"]]["configuration"]
    adaptation = []
    for prior in csv_rows(R2_OUT / "summary.csv"):
        b, c = prior["batch"], prior["cell"]
        current = lookup[b, c]
        if b in THINKING_BATCHES:
            adaptation.append(dict(
                batch=b, cell=c, configuration=current["configuration"], N=current["N"],
                adapted_C=prior["C"], adapted_W=prior["W"], adapted_U=prior["U"], adapted_ACC=prior["ACC"],
                v1_C=current["C"], v1_W=current["W"], v1_U=current["U"], v1_ACC=current["ACC"],
                delta_pp=100*(current["C"]-int(prior["C"]))/current["N"],
            ))
        else:
            assert all(str(current[k]) == prior[k] for k in ("N", "C", "W", "U", "ACC",
                                                             "delta_native_pp", "delta_loop_pp"))
    appendix = csv_rows(R2_OUT / "old_appendix.csv")
    for r in appendix:
        score = lookup.get((r["v1_source_batch"], r["cell"]))
        if score:
            assert int(r["N"]) == score["N"]
            r["v1_C"] = score["C"]
            r["delta_v1_minus_old_pp"] = 100*(score["C"]-int(r["old_C"]))/score["N"]
            r["v1_rule"] = "明确最终选择 v1"
    OUT.mkdir(exist_ok=False)
    csv_write(OUT / "summary.csv", summary)
    csv_write(OUT / "inventory.csv", inv)
    csv_write(OUT / "missing.csv", [r for r in inv if r["missing_source"]])
    csv_write(OUT / "old_appendix.csv", appendix)
    csv_write(OUT / "paired.csv", pairs)
    csv_write(OUT / "thinking_region_adaptation.csv", adaptation)
    write(HERE / "pair_members.jsonl", members)
    save(HERE / "whole_text_counts.json", dict(
        reviewed=sum(amended.values()), changed=len(changes),
        review_counts=[dict(batch=b, cell=c, classification=k, outcome=s, n=n)
                       for (b, c, k, s), n in sorted(amended.items())],
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("seal", "score"))
    args = parser.parse_args()
    {"seal": seal, "score": output}[args.step]()
