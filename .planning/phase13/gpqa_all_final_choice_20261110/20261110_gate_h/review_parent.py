"""Record individually adjudicated anonymous D14/Phase14 cases and evidence spans."""
import re

from prepare import HERE, rows, write


LONG = """
00021 D 00053 B 00058 D 00254 D 00344 C 00365 C 00441 D 00447 C
00493 C 00540 D 00541 D 00667 C 00731 B 00735 C 00777 B 00944 C
00958 B 00989 C 01007 D 01035 B 01111 A 01121 C 01137 C 01140 A
01147 C 01189 C 01219 D 01261 B 01270 C 01288 D 01305 C 01339 D
"""
TRAIN = """
00045 B 00046 A 00063 B 00067 C 00095 B 00104 B 00167 B 00208 B
00211 A 00222 B 00225 B 00228 C 00297 C 00362 U 00366 A 00385 C
00387 C 00395 A 00406 A 00407 C 00429 A 00456 A 00464 B 00465 B
00484 A 00489 C 00541 D 00543 B 00551 D 00567 U 00575 A 00592 U
00607 B 00621 A 00627 A 00634 D 00656 B 00661 B 00669 B 00670 A
00674 D 00681 C 00692 D 00699 U 00721 A 00726 C 00758 U 00762 C
00768 C 00772 A 00782 B 00805 C 00811 B 00851 B 00856 D 00969 A
00974 B 00975 A 00976 B 00980 C 00982 D 00998 A 01036 A 01044 B
01062 A 01076 C 01107 C 01120 A 01133 B 01143 A 01154 A 01162 A
01188 D 01198 B 01202 B 01203 A 01209 A 01268 B 01271 A 01304 B
01309 C 01343 A
"""
NOTES = {
    "train-00362": "Earlier B is followed by substantive conflicting probability derivation truncated mid-formula.",
    "train-00567": "Final C is juxtaposed with a contradictory declared fraction, with no resolution.",
    "train-00592": "B is attached to the equation printed under actual A, and the continuation is incomplete.",
    "train-00674": "Explicit D with matching 2 precedes clipped repeated heading; no substantive withdrawal.",
    "train-00699": "Truncated competing probability derivation and incomplete renewed explanation leave the choice unresolved.",
    "train-00758": "Final segment rejects the offered alternatives and does not commit to one.",
    "train-01143": "Explicit A with both matching values is complete before a clipped duplicate heading.",
    "train-01162": "Explicit A selects between duplicated option texts.",
    "train-01309": "Explicit C selects between duplicated option texts.",
    "long-00344": "Completed boxed C in the final section.",
    "long-00441": "Completed boxed D in the final section.",
}


def record(name, table):
    tokens = table.split()
    judgments = dict(zip(tokens[::2], tokens[1::2]))
    queue = [r for i in (1, 2, 3) for r in rows(HERE / f"blind_{name}_{i}.jsonl")]
    assert {r["id"].split("-")[1] for r in queue} == set(judgments)
    result = []
    for r in queue:
        rid = r["id"]
        pred = judgments[rid.split("-")[1]]
        t = r["completion"]
        end = len(t.removesuffix("<|im_end|>").rstrip())
        begin = max(r["answer_region_start"], end - 700)
        lines = list(re.finditer(r"(?im)^\s*(?:[#* ]+)?Final (?:Correct )?Answer\b", t[begin:end]))
        if name == "long" and len(lines) >= 2:
            begin += lines[-2].start()
        result.append(dict(id=rid, prediction=None if pred == "U" else pred,
                           support=t[begin:end], support_start=begin, support_end=end,
                           reason=NOTES.get(rid, "Completed final section or uniquely matching stated answer text."),
                           method="blind_semantic"))
    write(HERE / f"review_{name}_parent.jsonl", result)


if __name__ == "__main__":
    record("long", LONG)
    record("train", TRAIN)
