"""Load recorded completions, verify their provenance, and prepare the blind queue."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

from extract import auto, self_test


HERE = Path(__file__).resolve().parent
P13 = HERE.parents[1]
ROOT = HERE.parents[4]
ASSETS = ROOT / "资产"
REPORT11 = ASSETS / "报告/phase11"
D4 = ASSETS / "数据/phase13/hpc_gpqa_history/20261103_d4_restored/phase11_d4_gpqa_main"
D13 = REPORT11 / "gate-d13-gpqa-output-review-20261022T110000"
D10 = REPORT11 / "gate-d13-d10-addendum-20261022T041010Z"
OLD = P13 / "gpqa_full/expand_20261103T024500Z"
OLD_SCORE = P13 / "gpqa_full_score/20261103_full448"
G = P13 / "gpqa_retest_score_20261108/20261108_gate_g"
G_RUN = P13 / "gpqa_retest_20261104/full/20261104T094719Z_r3"
D14_RAW = HERE / "raw/D14"


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write(path, records):
    with path.open("x") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def output(batch, cell, index, identity, choices, text, path, truncated, **other):
    assert len(choices) == 4 and all(isinstance(x, str) for x in choices)
    assert isinstance(text, str) and isinstance(truncated, bool)
    return dict(batch=batch, cell=cell, index=index, identity=identity, choices=choices,
                completion=text, raw_path=str(path), truncated=truncated, **other)


def d4_pool():
    return list(rows(next(D4.glob("inputs/*/gpqa_main-prepared/gpqa_main.jsonl"))))


def d4_outputs():
    manifest = read(D4 / "manifest.json")
    pool = {p["identity"]: p for p in d4_pool()}
    for cell in manifest["cells"]:
        for shard in cell["raw_roots"]:
            relative = Path(shard["run_root"]).relative_to(manifest["remote_root"])
            base = D4 / relative
            if not (base / "records.jsonl").exists():
                base = D4 / "runs" / relative
            raw_path = base / "records.jsonl"
            observed = []
            for line, record in enumerate(rows(raw_path), 1):
                index = record["canonical_index"]
                if index not in shard["indices"]:
                    continue
                observed.append(index)
                item = pool[record["identity"]]
                assert item["source_index"] == index
                assert item["choice_labels"] == record["candidate_labels"] == list("ABCD")
                yield output("D4", cell["cell"], index, record["identity"], item["choices"],
                             record["generated_text"], raw_path, record["truncated"], raw_line=line)
            assert sorted(observed) == sorted(shard["indices"]), (raw_path, len(observed))


def thinking(record, batch):
    text = record["generated_text"]
    if batch not in {"D9", "D10", "D14"}:
        return False
    span = record["final_span"]
    # Some generations never enter an explicit think span. The 2507 template
    # supplies the opening marker before generation, so its no-close outputs
    # stay in reasoning. D9 only treats demonstrably opened reasoning as such.
    close = span.get("first_think_close_index")
    if close is not None:
        assert "</think>" in text
    return batch in {"D10", "D14"} or "<think>" in text or "</think>" in text


def d13_outputs():
    for root in (D13, D10):
        joins = {x["id"]: x for x in rows(root / "sealed/join-map.jsonl")}
        prior = {x["id"]: x for x in rows(root / "sealed/final-decisions-v1.jsonl")}
        for x in rows(root / "blind/all.jsonl"):
            j = joins[x["id"]]
            raw_path = Path(j["path"])
            record = read(raw_path)["record"]
            assert record["identity"] == j["identity"] and record["canonical_index"] == j["index"]
            assert record["generated_text"] == x["output"] and record["candidate_labels"] == list("ABCD")
            yield output(j["source"], j["cell"], j["index"], j["identity"],
                         [x["options"][c] for c in "ABCD"], x["output"], raw_path, record["truncated"],
                         thinking=thinking(record, j["source"]), previous=prior[x["id"]],
                         previous_source=f"{root}/sealed/final-decisions-v1.jsonl#{x['id']}")


def old_prompt_outputs():
    pool_path = ASSETS / "数据/phase13/gate_c/restored_20261102/instruct-pool.json"
    pool = {x["identity"]: x for x in read(pool_path)["rows"]}
    prior = {(x["cell_key"], x["identity"]): x for x in read(OLD_SCORE / "predictions_sealed.json")}
    for x in rows(OLD / "final_verification/blind_extractions.jsonl"):
        raw_path = Path(x["raw_record"])
        record = read(raw_path)
        cell, identity = x["cell_key"], x["identity"]
        p = pool[identity]
        assert (record["cell_key"], record["identity"]) == (cell, identity)
        assert p["input_ids"] == record["input_token_ids"]
        assert p["source_index"] == x["panel_index"] and p["choice_labels"] == list("ABCD")
        yield output("Phase13-旧prompt448", cell, p["source_index"], identity, p["choices"],
                     record["raw_completion"], raw_path, record["truncated"],
                     previous=prior[cell, identity],
                     previous_source=f"{OLD_SCORE}/predictions_sealed.json#{cell}/{p['source_index']}")


def gate_g_outputs():
    index = {(x["group_id"], x["source_index"]): x for x in rows(G_RUN / "canonical_local_index.jsonl")}
    for p in rows(G / "predictions_sealed.jsonl"):
        group, source_index = p["group"], p["source_index"]
        x = index.pop((group, source_index))
        raw_path = Path(x["local_path"])
        record = read(raw_path)
        assert p["identity"] == x["identity"] == record["identity"]
        assert p["raw_path"] == x["local_path"] and p["choices"] == record["choices"]
        assert p["truncated"] == x["truncated"] == record["truncated"]
        assert p["rule_version"] == "explicit_final_choice_v1"
        text = record["raw_completion"]
        start, end, support = p["support_start"], p["support_end"], p["support"]
        if start is not None and end is not None:
            assert 0 <= start <= end <= len(text) and text[start:end] == support, p["review_id"]
        assert p["predicted_letter"] in (*"ABCD", None)
        yield output("Phase13-新prompt448", group, source_index, p["identity"], p["choices"],
                     text, raw_path, p["truncated"], reused=dict(
                         prediction=p["predicted_letter"], support=support, support_start=start,
                         support_end=end, reason=p["unresolved_reason"], method=f"GateG_{p['source']}",
                         review_source=f"{G}/predictions_sealed.jsonl#{p['review_id']}"))
    assert not index


def d14_outputs():
    first, second = (read(D14_RAW / f"pool-{i}.json")["rows"] for i in range(2))
    key = lambda p: (p["identity"], p["source_index"], p["choice_labels"], p["choices"])
    assert [key(p) for p in first] == [key(p) for p in second]
    for item in rows(HERE / "D14_fetch.jsonl"):
        raw_path = HERE / item["path"]
        if raw_path.parent == D14_RAW or not raw_path.exists():
            continue
        record = read(raw_path)["record"]
        index = record["canonical_index"]
        p = first[index]
        assert p["identity"] == record["identity"] and p["source_index"] == index
        assert p["choice_labels"] == record["candidate_labels"] == list("ABCD")
        yield output("D14", raw_path.parent.name, index, p["identity"], p["choices"],
                     record["generated_text"], raw_path, record["truncated"],
                     thinking=thinking(record, "D14"), raw_oss=item["uri"])


def phase14_outputs():
    for group in ("CE", "SP", "FROB"):
        original = read(HERE / f"raw/Phase14/{group}/pool.json")["rows"]
        pool = {p["source_index"]: p for p in rows(HERE / f"raw/Phase14/{group}/panel.jsonl")}
        assert len(pool) == 448
        for p in original:
            rendered = pool[p["source_index"]]
            assert rendered["identity"] == p["identity"] and rendered["choices"] == p["choices"]
            assert rendered["displayed_choice_indices"] == list(range(4))
        for item in rows(HERE / "Phase14_fetch.jsonl"):
            raw_path = HERE / item["path"]
            if raw_path.parent.name != group or raw_path.name == "pool.json" or not raw_path.exists():
                continue
            r = read(raw_path)
            index = r["source_index"]
            p = pool[index]
            assert r["group_id"] == group and r["mode"] == "formal" and r["status"] == "OK"
            assert r["identity"] == p["identity"] and r["input_token_ids"] == p["input_ids"]
            assert p["choice_labels"] == list("ABCD")
            yield output("Phase14-训练终点448", group, index, r["identity"], p["choices"],
                         r["generated_text"], raw_path, r["truncated"], raw_oss=item["uri"])


def prepare(name, datasets):
    self_test()
    records = [item for loader in datasets for item in loader()]
    keys = [(x["batch"], x["cell"], x["index"]) for x in records]
    assert len(keys) == len(set(keys))
    random.Random(20261110).shuffle(records)
    queue, mapping = [], []
    for i, x in enumerate(records):
        review_id = f"{name}-{i:05d}"
        text = x.pop("completion")
        choices = x["choices"]
        thinking = x.get("thinking", False)
        fixed = x.pop("reused", None) or auto(text, choices, x["truncated"], thinking)
        if fixed is None:
            queue.append(dict(id=review_id, choices=choices, completion=text, truncated=x["truncated"],
                              answer_region_start=(text.index("</think>") + 8) if thinking else 0))
        mapping.append(dict(id=review_id, **x, decision=fixed))
    write(HERE / f"mapping_{name}.jsonl", mapping)
    for i in range(3):
        write(HERE / f"blind_{name}_{i+1}.jsonl", queue[i::3])
    print(name, len(records), "queued", len(queue),
          "methods", dict(Counter((x["decision"] or {}).get("method") for x in mapping)))


if __name__ == "__main__":
    pars = argparse.ArgumentParser()
    datasets = {"grid": [d4_outputs], "early": [d13_outputs, old_prompt_outputs],
                "ret": [gate_g_outputs], "long": [d14_outputs], "train": [phase14_outputs]}
    pars.add_argument("name", choices=datasets)
    args = pars.parse_args()
    prepare(args.name, datasets[args.name])
