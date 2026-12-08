"""Seal Gate H predictions, then join canonical gold and compute fixed-N tables."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import random

from catalog import (
    ARMS, COMMON, HISTORY, NEW448, OLD128, OLD448, PHASE14, entries, grid_names,
)
from prepare import ASSETS, D4, D10, D13, G, HERE, OLD, OLD_SCORE, P13, REPORT11, d4_pool, read, rows, write


NAMES = ("grid", "early", "long", "ret", "train")
OUT = ASSETS / "报告/phase13/gpqa_all_final_choice_20261110"


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def csv_write(path, records):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def reviewer_decisions(name):
    blind = {r["id"]: r for i in (1, 2, 3) for r in rows(HERE / f"blind_{name}_{i}.jsonl")}
    collected = {}
    for path in sorted(HERE.glob(f"review_{name}_*.jsonl")):
        for r in rows(path):
            ident = r.pop("id")
            assert ident not in collected, (path, ident)
            item = blind[ident]
            text = item["completion"]
            a, b = r["support_start"], r["support_end"]
            assert item["answer_region_start"] <= a <= b <= len(text), (path, ident)
            assert text[a:b] == r["support"], (path, ident)
            assert r["prediction"] in (*"ABCD", None) and r["reason"], (path, ident)
            assert r["prediction"] is None or a < b, (path, ident)
            collected[ident] = dict(r, review_source=f"{path}#{ident}")
    assert set(collected) == set(blind), (name, len(collected), len(blind))
    return collected


def seal():
    expected = {(x["batch"], x["cell"]): x["expected_n"] for x in entries()
                if not x["missing_source"] and x["membership"] == "完整面板"}
    anchor = {p["identity"]: (p["source_index"], p["choices"]) for p in d4_pool()}
    records, pair_index = [], set()
    methods = Counter()
    for name in NAMES:
        reviewed = reviewer_decisions(name)
        for r in rows(HERE / f"mapping_{name}.jsonl"):
            d = r.pop("decision")
            prior = r.pop("previous", None)
            prior_source = r.pop("previous_source", None)
            if d is None:
                d = reviewed.pop(r["id"])
            key = r["batch"], r["cell"], r["identity"]
            assert key not in pair_index and anchor[r["identity"]] == (r["index"], r["choices"])
            pair_index.add(key)
            methods[d["method"]] += 1
            records.append(dict(r, **d, rule_version="explicit_final_choice_v1",
                                previous_prediction=(prior.get("selected_label", prior.get("prediction"))
                                                     if prior else None),
                                previous_prediction_source=prior_source))
        assert not reviewed
    counts = Counter((r["batch"], r["cell"]) for r in records)
    assert counts == expected, (counts - Counter(expected), Counter(expected) - counts)
    assert all(r["prediction"] in (*"ABCD", None) for r in records)
    path = HERE / "predictions_sealed.jsonl"
    write(path, records)
    reread = list(rows(path))
    assert records == reread
    save(HERE / "prediction_seal.json", dict(
        sealed_at_utc=now(), total=len(records), distinct_configs=len(counts),
        batch_counts=dict(Counter(x["batch"] for x in records)), methods=dict(methods),
        rule=str(HERE / "RULES.md"), path=str(path), gold_read=False,
    ))
    print("sealed", len(records), "predictions", dict(methods))


def gold_maps():
    d4 = next(D4.glob("inputs/*/gpqa_main-prepared/sealed/gpqa_main-gold.jsonl"))
    sources = {"D4": d4, "D10": D10 / "sealed/D10-gold.jsonl"}
    sources.update({b: D13 / f"sealed/{b}-gold.jsonl" for b in ("D9", "D11", "D12")})
    maps = {}
    ids = [r["identity"] for r in sorted(d4_pool(), key=lambda x: x["source_index"])]
    for batch, path in sources.items():
        records = {r["identity"]: r for r in rows(path)}
        assert len(records) == len(ids) == 448 and set(records) == set(ids)
        rng = random.Random(20261008)
        for ident in ids:
            order = list(range(4))
            rng.shuffle(order)
            x = records[ident]
            assert x["gold_letter"] == "ABCD"[order.index(0)]
            if "option_source_indices" in x:
                assert x["option_source_indices"] == order
        maps[batch] = {ident: r["gold_letter"] for ident, r in records.items()}
        assert maps[batch] == maps["D4"]
    for batch in ("D14", OLD448, NEW448, PHASE14):
        maps[batch] = maps["D11"]
        sources[batch] = sources["D11"]
    return maps, sources


def grouped_scoring():
    sealed = read(HERE / "prediction_seal.json")
    predictions = list(rows(HERE / "predictions_sealed.jsonl"))
    assert len(predictions) == sealed["total"]
    started = now()
    assert started >= sealed["sealed_at_utc"]
    maps, gold_paths = gold_maps()
    save(HERE / "gold_join.json", dict(prediction_sealed_utc=sealed["sealed_at_utc"],
                                      gold_join_started_utc=started,
                                      sources={k: str(v) for k, v in gold_paths.items()},
                                      option_order="full Main448 shuffle replay with random.Random(20261008)",
                                      identity_and_actual_choice_order_match=True))
    grouped = defaultdict(dict)
    scored = []
    for p in predictions:
        b, c, i = p["batch"], p["cell"], p["identity"]
        label = maps[b][i]
        outcome = "U" if p["prediction"] is None else ("C" if p["prediction"] == label else "W")
        assert i not in grouped[b, c]
        grouped[b, c][i] = outcome
        scored.append(dict(p, gold_letter=label, gold_source=str(gold_paths[b]), outcome=outcome))
    write(HERE / "scored_rows.jsonl", scored)
    core = {(r["cell"], r["identity"]): r for r in scored if r["batch"] == OLD448}
    members = read(OLD / "reuse_mapping.json")
    assert len(members) == 768
    for item in members:
        cell, ident = item["cell_key"], item["identity"]
        assert item["raw_record"] == core[cell, ident]["raw_path"]
        grouped[OLD128, cell][ident] = grouped[OLD448, cell][ident]
    common = read(P13 / "gpqa_common_score/20261103_common_snapshot/members.json")
    assert len(common) == 426
    for item in common:
        ident = item["identity"]
        for cell in ARMS:
            grouped[COMMON, cell][ident] = grouped[OLD448, cell][ident]
    assert len({frozenset(grouped[OLD128, cell]) for cell in ARMS}) == 1
    assert set(grouped[OLD128, "Native"]) <= set(grouped[COMMON, "Native"])
    write(HERE / "subset_membership.jsonl", (
        dict(view=batch, parent=OLD448, cell=cell, identity=ident)
        for (batch, cell), items in grouped.items() if batch in (OLD128, COMMON) for ident in items
    ))
    return grouped, scored


def paired(grouped, x, ref):
    b, cell = x["batch"], x["cell"]
    target, reference = grouped[b, cell], grouped[b, ref]
    assert set(target) == set(reference)
    identities = sorted(target, key=lambda ident: int(ident.rsplit(":", 1)[1]))
    m = Counter((target[i], reference[i]) for i in identities)
    gains = [i for i in identities if target[i] == "C" and reference[i] != "C"]
    losses = [i for i in identities if target[i] != "C" and reference[i] == "C"]
    delta = len(gains) - len(losses)
    assert delta == sum(t == "C" for t in target.values()) - sum(r == "C" for r in reference.values())
    assert sum(m.values()) == len(target)
    return dict(batch=b, target=cell, reference=ref, N=len(target), gain=len(gains),
                loss=len(losses), delta_correct=delta, delta_pp=100 * delta / len(target),
                **{f"{t}{r}": m[t, r] for t in "CWU" for r in "CWU"}), gains, losses


def tables(grouped, scored, *, include_phase14=True):
    inventory, summary, pairs, pair_members = [], [], [], []
    meta = entries(include_phase14=include_phase14)
    methods = Counter((r["batch"], r["cell"], r["method"]) for r in scored)
    auto_correct = Counter((r["batch"], r["cell"]) for r in scored if r["outcome"] == "C"
                           and (r["method"] == "automatic_terminal" or r["method"] == "GateG_automatic"))
    for x in meta:
        b, c = x["batch"], x["cell"]
        outcomes = grouped.get((b, c))
        state = ("统一 v1" if outcomes else "复用 D4" if b == "D5 reference0" else "缺原文，未重评")
        inventory.append(dict(x, readable_raw_n=(len(outcomes) if outcomes else
                                                len(grouped["D4", c]) if b == "D5 reference0" else 0),
                              status=state, automatic=sum(n for (bb, cc, m), n in methods.items()
                                                          if (bb, cc) == (b, c) and m.startswith("automatic")),
                              semantic=sum(n for (bb, cc, m), n in methods.items()
                                           if (bb, cc) == (b, c) and m in ("blind_semantic", "blind_whole_output")),
                              reused_gate_g=sum(n for (bb, cc, m), n in methods.items()
                                                if (bb, cc) == (b, c) and m.startswith("GateG_"))))
        if not outcomes:
            continue
        n = x["expected_n"]
        counts = Counter(outcomes.values())
        assert n == len(outcomes) == sum(counts[state] for state in "CWU")
        correct, wrong, unresolved = (counts[s] for s in "CWU")
        line = dict(x, N=n, C=correct, W=wrong, U=unresolved, ACC=correct / n,
                    lower=correct / n, upper=(correct + unresolved) / n,
                    auto_only_C=auto_correct[b, c] if b not in (OLD128, COMMON) else "",
                    delta_native_pp="", delta_loop_pp="", native_reference="", loop_reference="")
        for role in ("native", "loop"):
            match = next((ref for ref in meta if ref["batch"] == b and ref["prompt"] == x["prompt"]
                          and ref["policy"] == role and (role == "native" or ref["k"] == x["k"])), None)
            if match is None or (b, match["cell"]) not in grouped or match["cell"] == c:
                continue
            compare, gains, losses = paired(grouped, x, match["cell"])
            pairs.append(dict(comparison=role, **compare))
            pair_members.append(dict(compare, gain_identities=gains, loss_identities=losses))
            line[f"delta_{role}_pp"] = compare["delta_pp"]
            line[f"{role}_reference"] = compare["reference"]
        summary.append(line)
    assert len(summary) == len(grouped)
    return inventory, summary, pairs, pair_members


def historical(summary):
    mapped = {}
    for x in summary:
        c = x["cell"]
        mapped[x["batch"], c] = x
        if c.startswith("gpqa_main-"):
            mapped[x["batch"], grid_names(c)] = x
    result = []

    def add(batch, cell, method, n, c, path):
        x = mapped.get((batch, cell))
        if x:
            assert x["N"] == n
        result.append(dict(batch=batch, configuration=cell, old_rule=method,
                           N=n, old_C=c, old_ACC=c/n,
                           v1_C=x["C"] if x else "",
                           delta_v1_minus_old_pp=100*(x["C"]-c)/n if x else "",
                           source=str(path)))

    path = HISTORY / "all-gpqa-scoring-views.json"
    aliases = {"D4-8192": "D4", "D-2048": "D/2048", "D6-fresh12": "D6"}
    for x in read(path)["rows"]:
        batch = x["raw_generation_group"]
        if batch not in {"D5-repeat1", "D5-repeat2"}:
            add(aliases.get(batch, batch), x["configuration"], x["scoring"], x["n"], x["correct"], path)
    path = HISTORY / "D5-GPQA-only.json"
    for x in read(path)["cells"]:
        batch = f"D5 repeat{x['repeat']}" if x["repeat"] else "D5 reference0"
        add(batch, x["cell_id"], "wholeS2", x["n"], x["correct"], path)
    for batch, path in (
        ("D10", D10 / "scoring/original-S2-analysis.json"),
        ("D14", REPORT11 / "gate-d14-thinking2507-32768-20261028/analysis-32768.json"),
    ):
        for x in read(path)["cells"]:
            add(batch, x["cell"], "wholeS2", x["n"], x["correct"], path)
    for batch, path in ((OLD448, OLD_SCORE / "summary.json"),
                        (COMMON, P13 / "gpqa_common_score/20261103_common_snapshot/summary.json")):
        for x in read(path):
            add(batch, x["arm"], "旧版最终选择", x["N"], x["C"], path)
    path = P13.parent / "phase14/gate_d/final_20261108/summary.json"
    for group, x in read(path)["groups"].items():
        add(PHASE14, group, "strict last line", x["N"], x["C"], path)
    return result


def score():
    grouped, scored = grouped_scoring()
    inv, summary, pairs, pair_members = tables(grouped, scored)
    old = historical(summary)
    OUT.mkdir(parents=True, exist_ok=False)
    csv_write(OUT / "inventory.csv", inv)
    csv_write(OUT / "summary.csv", summary)
    csv_write(OUT / "paired.csv", pairs)
    csv_write(OUT / "old_appendix.csv", old)
    csv_write(OUT / "missing.csv", [x for x in inv if x["missing_source"]])
    write(HERE / "pair_members.jsonl", pair_members)
    print("scored", len(scored), "unique completions;", len(summary), "result rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("seal", "score"))
    args = parser.parse_args()
    {"seal": seal, "score": score}[args.stage]()
