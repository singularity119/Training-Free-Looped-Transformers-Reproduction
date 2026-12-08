"""Validate anonymous audit outputs and record a gold-free integrator decision."""
from collections import Counter
from pathlib import Path
import sys

R2 = Path(__file__).resolve().parent
sys.path.insert(0, str(R2.parent / "20261110_gate_h"))
from prepare import rows, write
from score import save


REOPENED = {
    "check-007": "The prior C is followed by an explicit resumption of choice checking and a clipped comparison.",
    "check-025": "After D the output returns to checking multiple actual alternatives and stops mid-list.",
    "check-028": "The B preference depends on a competing reading of the filling factor that is still being revisited at cutoff.",
    "check-029": "The complete count is followed by a contrast with the available options and the comparison is clipped.",
    "check-034": "An explicit new check starts after D and clips the proposed option before the check is complete.",
    "check-035": "An explicit new choice check after A is incomplete.",
    "check-053": "The final 'Wait,' immediately interrupts the prior commitment; the intended correction is indeterminate.",
    "check-101": "The trailing new qualifier following the recheck is cut off and leaves the earlier choice under reconsideration.",
}


def main():
    decisions = []
    for part in (1, 2, 3):
        blind = {r["id"]: r for r in rows(R2 / f"blind_{part}.jsonl")}
        first = list(rows(R2 / f"review_{part}.jsonl"))
        assert len(first) == len(blind) == len({r["id"] for r in first})
        assert {r["id"] for r in first} == set(blind)
        for r in first:
            i = r["id"]
            text = blind[i]["completion"]
            start, end = r["support_start"], r["support_end"]
            assert 0 <= start < end <= len(text) and text[start:end] == r["support"]
            assert r["prediction"] in (*"ABCD", None)
            reason = REOPENED.get(i)
            new = dict(r, initial_blind_choice=r["prediction"], reviewer_partition=part)
            if reason:
                assert r["prediction"] is not None
                end = len(text)
                new.update(prediction=None, support_end=end, support=text[start:end], reason=reason)
            decisions.append(new)
    assert len(decisions) == 112
    assert len({x["id"] for x in decisions}) == 112
    support_counts = Counter(x["prediction"] or "U" for x in decisions)
    save(R2 / "d10_review_summary.json", dict(
        review_count=len(decisions),
        initial_completed=sum(x["initial_blind_choice"] is not None for x in decisions),
        conservative_integrator_U=len(REOPENED), completed=112-support_counts["U"],
        unresolved=support_counts["U"], gold_joined=False,
        subset="Only prior D13-selected records among D10 records with no producer close token",
    ))
    write(R2 / "d10_whole_output_diagnostic.jsonl", sorted(decisions, key=lambda r: r["id"]))


if __name__ == "__main__":
    main()
