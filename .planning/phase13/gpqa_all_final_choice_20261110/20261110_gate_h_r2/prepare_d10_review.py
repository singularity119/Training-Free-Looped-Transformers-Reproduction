"""Verify D10 producer boundaries and project 112 anonymous review cases."""
from collections import Counter
from pathlib import Path
import random
import sys

R2 = Path(__file__).resolve().parent
FIRST = R2.parent / "20261110_gate_h"
sys.path.insert(0, str(FIRST))
from prepare import read, rows, write
from score import save


def main():
    review, private, boundaries = [], [], []
    candidates = [r for r in rows(FIRST / "predictions_sealed.jsonl")
                  if r["batch"] == "D10"]
    assert len(candidates) == 1344
    random.Random(20261110).shuffle(candidates)
    counts = Counter()
    for p in candidates:
        r = read(Path(p["raw_path"]))["record"]
        span = r["final_span"]
        ids = r["generated_token_ids"]
        opened, closed = span["think_open_id"], span["think_close_id"]
        closes = [n for n, token in enumerate(ids) if token == closed]
        assert span["scoring_region"] == "whole_generated_output"
        assert (opened, closed) == (151667, 151668)
        assert span["prompt_think_open_count"] == 1
        assert span["generated_think_close_count"] == len(closes)
        assert span["first_think_close_index"] == (closes[0] if closes else None)
        assert span["unclosed_thinking"] == (not closes)
        if closes:
            continue
        assert span["final_token_count"] == 0 and span["final_text"] == ""
        assert "</think>" not in r["generated_text"]
        assert p["prediction"] is None and p["reason"] == "no_completed_think_boundary"
        counts[p["cell"], r["end_reason"]] += 1
        boundaries.append(dict(id=p["id"], cell=p["cell"], source=p["raw_path"],
                               identity=p["identity"], end_reason=r["end_reason"],
                               max_new_tokens=r["max_new_tokens"],
                               generated_token_count=r["generated_token_count"],
                               prompt_think_open_count=span["prompt_think_open_count"],
                               generated_think_open_count=ids.count(opened),
                               generated_think_close_count=len(closes),
                               final_token_range=span["final_token_range"],
                               producer_scoring_region=span["scoring_region"],
                               previously_selected=p["previous_prediction"] is not None))
        if p["previous_prediction"] is not None:
            opaque = f"check-{len(review) + 1:03d}"
            review.append(dict(id=opaque, choices=p["choices"], completion=r["generated_text"],
                               truncated=r["truncated"]))
            private.append(dict(id=opaque, original_id=p["id"], raw_path=p["raw_path"]))
    assert len(boundaries) == 501 and len(review) == 112
    assert Counter(x["end_reason"] for x in boundaries) == {"length_limit": 498, "eos": 3}
    write(R2 / "producer_boundaries_501.jsonl", boundaries)
    write(R2 / "private_review_map.jsonl", private)
    for i in range(3):
        write(R2 / f"blind_{i+1}.jsonl", review[i::3])
    save(R2 / "producer_boundary_check.json", dict(
        records=1344, no_close=501, old_selected_no_close=112,
        token_open=151667, token_close=151668,
        prompt_open_count_all=1, generated_close_rechecked_all=True,
        producer_final_span_is_diagnostic=True,
        counts=[dict(cell=c, end_reason=e, rows=n) for (c, e), n in sorted(counts.items())],
    ))


if __name__ == "__main__":
    main()
