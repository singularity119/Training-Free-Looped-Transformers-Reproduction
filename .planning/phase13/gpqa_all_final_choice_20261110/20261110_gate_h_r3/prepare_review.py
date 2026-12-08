"""Freeze affected thinking outputs for the whole-text v1 review."""
from collections import Counter
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
FIRST = HERE.parent / "20261110_gate_h"
R2 = HERE.parent / "20261110_gate_h_r2"
sys.path.insert(0, str(FIRST))
from prepare import read, rows, write
from score import save

THINKING_BATCHES = {"D9", "D10", "D14"}


def main():
    reuse = {r["id"]: r for r in rows(R2 / "d10_whole_output_diagnostic.jsonl")}
    reuse_map = {r["original_id"]: r["id"] for r in rows(R2 / "private_review_map.jsonl")}
    reused_inputs = {r["id"]: r for i in (1, 2, 3) for r in rows(R2 / f"blind_{i}.jsonl")}
    assert set(reuse_map.values()) == set(reuse) == set(reused_inputs)
    candidates = [x for x in rows(FIRST / "predictions_sealed.jsonl")
                  if x["batch"] in THINKING_BATCHES and x["prediction"] is None]
    random.Random(20261110).shuffle(candidates)
    queue, private, prior = [], [], []
    affected = Counter()
    for n, r in enumerate(candidates, 1):
        p = read(Path(r["raw_path"]))["record"]
        assert p["identity"] == r["identity"] and p["canonical_index"] == r["index"]
        close_token = p["final_span"]["think_close_id"]
        has_close = close_token in p["generated_token_ids"]
        assert has_close == (p["final_span"]["first_think_close_index"] is not None)
        classification = "closed_prior_U" if has_close else "unclosed"
        assert has_close == (r["reason"] != "no_completed_think_boundary")
        affected[r["batch"], classification] += 1
        rid = f"V{n:04d}"
        private.append(dict(id=rid, original_id=r["id"], batch=r["batch"], cell=r["cell"],
                            identity=r["identity"], index=r["index"], raw_path=r["raw_path"],
                            classification=classification))
        item = dict(id=rid, choices=r["choices"], completion=p["generated_text"],
                    truncated=r["truncated"])
        old_id = reuse_map.pop(r["id"], None)
        if old_id is None:
            queue.append(item)
            continue
        assert classification == "unclosed"
        old_item = reused_inputs[old_id]
        assert {k: v for k, v in item.items() if k != "id"} == {k: v for k, v in old_item.items() if k != "id"}
        d = reuse[old_id]
        assert p["generated_text"][d["support_start"]:d["support_end"]] == d["support"]
        prior.append(dict(id=rid, prediction=d["prediction"], support=d["support"],
                          support_start=d["support_start"], support_end=d["support_end"],
                          reason=d["reason"], source=f"{R2}/d10_whole_output_diagnostic.jsonl#{old_id}"))
    assert not reuse_map and len(prior) == 112 and len(queue) == 489
    assert affected == {("D9", "unclosed"): 11, ("D10", "unclosed"): 501, ("D14", "unclosed"): 4,
                        ("D9", "closed_prior_U"): 1, ("D10", "closed_prior_U"): 84}
    write(HERE / "private_review_map.jsonl", private)
    write(HERE / "review_reused.jsonl", prior)
    for i in range(3):
        write(HERE / f"blind_{i+1}.jsonl", queue[i::3])
    save(HERE / "affected_coverage.json", dict(
        rows=len(private), reused=len(prior), newly_reviewed_expected=len(queue),
        groups=[dict(batch=b, classification=c, n=n) for (b, c), n in sorted(affected.items())],
    ))


if __name__ == "__main__":
    main()
