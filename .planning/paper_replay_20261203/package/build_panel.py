"""Rebuild the frozen replay panel from the two historical runs, entirely on CPU.

Run with 资产/数据/phase13_2/venv_gate_a/bin/python and the original workspace.
Only the 684 requested identities and three requested configurations are read
from the raw generation archive. No generation or historical rescoring is used.
"""
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import tokenizers
import transformers
from transformers import AutoTokenizer


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
WS = REPO.parent
PHASE = REPO / ".planning/phase13_2"
GATE = PHASE / "gate_e"
SFA = PHASE / "sfa_q35_4b_20261123/resume_pack4_20261124100059"
META = WS / "资产/数据/phase13_2/model_metadata"
GATE_SCORES = WS / "资产/报告/phase13_2/gate_e/w13_17/per_question.csv"
SFA_SCORES = SFA / "sealed16.jsonl"
OUT = HERE / "data"
SEED = 20261203
BENCHES = ("gpqa_main", "logiqa2")
STRATA = ("gain", "loss", "both_correct", "both_noncorrect")
CONFIGS = {"native": "Native", "k2": "LoopK2", "sfa": "sfa_current_t_m2_l1.0"}
sys.path.insert(0, str(REPO / "src"))
from tflt.loopscope.phase13_2.evaluation_scoring import answer_options

# These imports resolve to the sealed SFA package. The generic record check
# used here for the two Gate E arms has the same frozen invariants.
sys.path.insert(0, str(SFA / "package"))
from entry import verify as verify_sfa
from evaluation_worker import validate_record
from tflt.loopscope.phase13_2.probe import locate_answer


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def get_scores():
    by_id = defaultdict(dict)
    with GATE_SCORES.open() as f:
        for r in csv.DictReader(f):
            if r["benchmark"] not in BENCHES or r["config_name"] not in ("Native", "LoopK2"):
                continue
            key = r["identity"]
            source = "native" if r["config_name"] == "Native" else "k2"
            check(source not in by_id[key], "duplicate historical score")
            r["prediction"] = r["prediction"] or None
            r["truncated"] = {"True": True, "False": False}[r["truncated"]]
            check(r["needs_review"] == "False", "unsealed Gate E review")
            by_id[key][source] = r
    with SFA_SCORES.open() as f:
        for r in map(json.loads, f):
            if r["benchmark"] not in BENCHES or r["config_name"] != CONFIGS["sfa"]:
                continue
            sources = by_id[r["identity"]]
            check(set(sources) == {"native", "k2"}, "missing or duplicate score")
            check(not r["needs_review"], "unsealed SFA review")
            target = sources["k2"]["gold"]
            check(sources["native"]["gold"] == target, "unpaired gold")
            r["outcome"] = "U" if r["prediction"] is None else ("C" if r["prediction"] == target else "W")
            sources["sfa"] = r
    return by_id


def first_divergence(left, right):
    for j, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return dict(status="diverged", token_index=j, k2_token_id=a, sfa_token_id=b)
    return dict(status="identical" if len(left) == len(right) else "prefix_only", token_index=None)


def files_for(root, indices, sealed=False):
    paths = {}
    for p in root.glob("**/records/*.json"):
        i = int(p.stem.split("-")[0])
        if i not in indices:
            continue
        if sealed:
            check(digest(p) == p.stem.split("-")[1], f"bad sealed record {i}")
        if i in paths:
            check(p.read_bytes() == paths[i].read_bytes(), f"conflicting raw records {i}")
        else:
            paths[i] = p
    check(set(paths) == indices, "incomplete archive lookup")
    return paths


def load_source(tok, path, row, source, cell, pair_index, score, input_ids, labels):
    raw = read_json(path)
    if source == "sfa":
        verify_sfa(raw, row, dict(cell, benchmark=row["benchmark"]), pair_index)
    else:
        validate_record(raw, row, cell, 13, pair_index)
    check(raw["input_ids"] == input_ids, "archived prompt IDs differ from formal template")
    check(raw["benchmark"] == row["benchmark"] == score["benchmark"], "benchmark mismatch")
    check(raw["truncated"] == score["truncated"], "truncation mismatch")
    ids = raw["generated_ids"]
    for skip, field in [(True, "generated_text"), (False, "raw_generated_text")]:
        check(tok.decode(ids, skip_special_tokens=skip, clean_up_tokenization_spaces=False)
              == raw[field], f"archived text/ID mismatch at {pair_index}")
    anchor = asdict(locate_answer(tok, ids, allowed_letters="".join(labels),
                                  truncated=raw["truncated"], terminal_token_ids=[248046]))
    runtime = raw["provenance"].get("runtime", raw["provenance"])
    return dict(config_name=raw["config_name"], pair_index=pair_index,
                archive_file=str(path.relative_to(WS)), archive_sha256=digest(path),
                runtime={k: runtime[k] for k in ("gpu", "checkpoint", "python", "torch", "transformers",
                                                  "cuda", "kernel_policy", "dtype", "attention", "batch_size")},
                generated_ids=ids, generated_text=raw["generated_text"],
                raw_generated_text=raw["raw_generated_text"], stop_reason=raw["stop_reason"],
                terminal_token_id=raw["terminal_token_id"], truncated=raw["truncated"],
                prediction=score["prediction"], outcome=score["outcome"], score_method=score["method"],
                review_id=score["review_id"], anchor=anchor,
                anchor_vs_sealed=("unlocated" if anchor["status"] != "ok" else
                                  "sealed_unresolved" if score["prediction"] is None else
                                  "matches" if anchor["value"] == score["prediction"] else "disagrees"))


def choose(candidates):
    rng = random.Random(SEED)
    chosen = []
    for bench in BENCHES:
        groups = {}
        for stratum in STRATA:
            pool = sorted((r for r in candidates if r["benchmark"] == bench and
                           r["stratum"] == stratum and r["eligibility_tier"] > 0),
                          key=lambda r: r["identity"])
            if stratum in ("both_correct", "both_noncorrect"):
                group = []
                for tier in (3, 2, 1):
                    allowed = [r for r in pool if r["eligibility_tier"] == tier]
                    group.extend(rng.sample(allowed, min(len(allowed), 10 - len(group))))
                check(len(group) == 10, f"insufficient controls for {bench}/{stratum}")
                groups[stratum] = group
            else:
                groups[stratum] = pool
        # Two per stratum, sampled within the already selected panel. Fill any
        # missing trial slots without exceeding eight. No extra replays.
        trial = set()
        for group in groups.values():
            trial.update(r["identity"] for r in rng.sample(group, min(2, len(group))))
        selected = [r for group in groups.values() for r in group]
        extra = [r for r in selected if r["identity"] not in trial]
        trial.update(r["identity"] for r in rng.sample(extra, min(len(extra), 8-len(trial))))
        for r in selected:
            r["canary"] = r["identity"] in trial
            chosen.append(r)
    chosen.sort(key=lambda r: (not r["canary"], BENCHES.index(r["benchmark"]), r["formal_index"]))
    for i, r in enumerate(chosen):
        r["panel_index"] = i
    return chosen


def write_jsonl(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def main():
    check(transformers.__version__ == "5.3.0" and tokenizers.__version__ == "0.22.2",
          "use the frozen Gate A tokenizer environment")
    tok = AutoTokenizer.from_pretrained(META, local_files_only=True)
    gate_panel, sfa_panel = GATE / "freeze_v1/formal.jsonl", SFA / "package/formal.jsonl"
    check(digest(gate_panel) == digest(sfa_panel), "ordered input or option mismatch")
    with gate_panel.open() as f:
        rows = list(map(json.loads, f))
    n = len(rows)
    wanted = {i for i, r in enumerate(rows) if r["benchmark"] in BENCHES}
    check((n, len(wanted)) == (2143, 684), "panel cardinality")
    scores = get_scores()
    check(set(scores) == {rows[i]["identity"] for i in wanted}, "different scored identities")
    gate_window = next(w for w in read_json(GATE / "freeze_v1/manifest.json")["windows"]
                       if w["window"] == [13, 17])
    gate_cells = gate_window["configurations"]
    sfa_cells = read_json(SFA / "package/run.json")["cells"]
    specs = {}
    for source, name in CONFIGS.items():
        cells = sfa_cells if source == "sfa" else gate_cells
        group, = [j for j, cell in enumerate(cells) if cell["group_id"] == name]
        specs[source] = group * n, cells[group]
    gate_paths = files_for(GATE / "w13_17/attempt01/readback",
                           {specs[s][0]+i for s in ("native", "k2") for i in wanted})
    sfa_paths = files_for(SFA / "readback", {specs["sfa"][0]+i for i in wanted}, sealed=True)
    candidates = []
    for i in sorted(wanted):
        row = rows[i]
        identity = row["identity"]
        options, labels = answer_options(row)
        check(labels == list("ABCD") and len(options) == 4, "ordered options mismatch")
        input_ids = tok.apply_chat_template([{"role": "user", "content": row["user_message"]}],
                        tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False)
        sources = {}
        for s, (offset, cell) in specs.items():
            idx = offset+i
            path = (sfa_paths if s == "sfa" else gate_paths)[idx]
            sources[s] = load_source(tok, path, row, s, cell, idx, scores[identity][s], input_ids, labels)
        k, s = sources["k2"], sources["sfa"]
        divergence = first_divergence(k["generated_ids"], s["generated_ids"])
        n_anchor = sum(v["anchor"]["status"] == "ok" for v in (k,s))
        tier = (n_anchor+1) if n_anchor else int(divergence["status"] == "diverged")
        strata = {(False,True): "gain", (True,False): "loss",
                  (True,True): "both_correct", (False,False): "both_noncorrect"}
        candidates.append(dict(identity=identity, formal_index=i, benchmark=row["benchmark"],
               source_index=row["source_index"], source_revision=row["source_revision"],
               input_ids=input_ids, choice_labels=labels, choices=[o["text"] for o in options],
               gold=scores[identity]["k2"]["gold"], sources=sources, first_divergence=divergence,
               stratum=strata[k["outcome"]=="C",s["outcome"]=="C"], eligibility_tier=tier))
    for bench, gains, losses in [("gpqa_main",36,29), ("logiqa2",16,7)]:
        g=Counter(r["stratum"] for r in candidates if r["benchmark"]==bench)
        check((g["gain"],g["loss"]) == (gains,losses), "historical flip counts differ")
    panel = choose(candidates)
    check(len(panel) <= 128 and len({r["identity"] for r in panel}) == len(panel), "panel limit")
    OUT.mkdir(exist_ok=True, parents=True)
    write_jsonl(OUT / "panel.jsonl", panel)
    audit = []
    for r in candidates:
        a = {k:r[k] for k in ["formal_index","identity","benchmark","stratum","eligibility_tier","first_divergence"]}
        a.update(selected="panel_index" in r, panel_index=r.get("panel_index"), canary=r.get("canary", False))
        a["sources"] = {s:{k:v[k] for k in ("anchor","outcome","prediction","truncated",
                              "anchor_vs_sealed","score_method","archive_file","archive_sha256")}
                        for s,v in r["sources"].items()}
        audit.append(a)
    write_jsonl(OUT / "candidates.jsonl", audit)
    stats = {}
    for b in BENCHES:
        stats[b] = {}
        for g in STRATA:
            rows_bg = [r for r in audit if r["benchmark"]==b and r["stratum"]==g]
            selected = [r for r in rows_bg if r["selected"]]
            stats[b][g] = dict(raw=len(rows_bg),eligible=sum(r["eligibility_tier"]>0 for r in rows_bg),
                    tiers=dict(Counter(r["eligibility_tier"] for r in rows_bg)),selected=len(selected),
                    canary=sum(r["canary"] for r in selected),
                    divergence_status=dict(Counter(r["first_divergence"]["status"] for r in selected)),
                    selected_anchor_status={s:dict(Counter(r["sources"][s]["anchor"]["status"]
                                                           for r in selected)) for s in CONFIGS})
    summary = dict(seed=SEED, candidates=len(candidates), selected=len(panel), replays=5*len(panel),
            canary=sum(r["canary"] for r in panel), stats=stats, panel_sha256=digest(OUT/"panel.jsonl"),
            candidate_audit_sha256=digest(OUT/"candidates.jsonl"), panel_inputs_sha256=digest(gate_panel),
            provenance={str(p.relative_to(WS)):digest(p) for p in [GATE_SCORES, SFA_SCORES,
                gate_panel, sfa_panel, META/"tokenizer.json", META/"tokenizer_config.json",
                META/"chat_template.jinja", REPO/"src/tflt/loopscope/phase13_2/evaluation_scoring.py",
                SFA/"package/src/tflt/loopscope/phase13_2/probe.py"]},
            tiers={"3":"both K2/SFA answer anchors","2":"one K2/SFA answer anchor",
                   "1":"only a shared pre-divergence prediction","0":"neither fork nor K2/SFA answer anchor"},
            selection="All eligible gains/losses. Controls: tier 3 then 2 then 1, sample within tier 10 total per group. RNG random.Random(seed), groups in BENCHES/STRATA order, lexicographic identity before sampling. Pilot from selected: two per stratum per benchmark with the same advancing RNG.",
            schema="Zero-based generated token index j predicts the next token after L+j−1. Histories and sealed score methods are source-specific.")
    (OUT / "selection.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({k:summary[k] for k in ("candidates","selected","canary","replays","panel_sha256")}))


if __name__ == "__main__":
    main()
