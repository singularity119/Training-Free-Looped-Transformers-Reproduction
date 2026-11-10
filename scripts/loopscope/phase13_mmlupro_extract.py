#!/usr/bin/env python3
"""Gold-free Gate I initial extraction and anonymized review preparation.

Run only after the executor has verified complete coverage. This script never
loads answers or computes correctness. Pending review is not a final U verdict.
"""
import argparse
import json
from pathlib import Path
import random
import re
import unicodedata

from tflt.loopscope.phase11_mmlupro_s2 import extract_mmlupro_s2

MARKER = re.compile(
    r"^(?:(?:the\s+)?(?:final|correct)\s+answer|the\s+answer|answer|最终答案)"
    r"(?:\s+(?:is|would be)\b|\s*[:：]|$)\s*(.*)$", re.I)
FINAL = re.compile(r"^(?:the\s+)?final\s+answer\b|^最终答案", re.I)
EOS = re.compile(r"(?:\s*(?:<\|im_end\|>|<\|endoftext\|>))+\s*$")
LETTER = re.compile(r"(?:option\s+)?(?:\(\s*([A-Z])\s*\)|\[\s*([A-Z])\s*\]|([A-Z]))[.!。]?", re.I | re.ASCII)
LABEL_TEXT = re.compile(r"(?:option\s+)?(?:\(([A-Z])\)|\[([A-Z])\]|([A-Z]))(?:\s*[.:：\-–—]\s*|\s+)(.+)", re.I | re.ASCII)
BOX = re.compile(r"\\boxed\s*\{(.*)\}[.!。]?")
LATEX_LETTER = re.compile(r"\\(?:text|mathrm|mathbf)\s*\{\s*([A-Z])\s*\}", re.I | re.ASCII)


def labels_for(choices):
    if not isinstance(choices, (list, tuple)) or not 2 <= len(choices) <= 26:
        raise ValueError("actual choices must contain 2..26 options")
    if any(not isinstance(choice, str) or not choice for choice in choices):
        raise ValueError("actual option text must be nonempty strings")
    return "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(choices)]


def clean(value):
    value = re.sub(r"^\s*#{1,6}\s+", "", value.strip())
    return value.replace("**", "").replace("__", "").strip(" \t`$")


def norm(value):
    return " ".join(unicodedata.normalize("NFC", clean(value)).split()).rstrip(".。")


def letter(match):
    return next(part.upper() for part in match.groups()[:3] if part)


def unique_text(value, choices):
    labels = [label for label, text in zip(labels_for(choices), choices) if norm(value) == norm(text)]
    return labels[0] if len(labels) == 1 else None


def surface(value, choices):
    labels = labels_for(choices)
    value = clean(value)
    boxed = BOX.fullmatch(value)
    if boxed:
        value = clean(boxed[1])
    latex = LATEX_LETTER.fullmatch(value)
    if latex:
        value = latex[1]
    match = LETTER.fullmatch(value)
    if match:
        selected = letter(match)
        return (selected, "letter") if selected in labels else (None, "out_of_range")
    exact = unique_text(value, choices)
    if exact:
        return exact, "unique_exact_option_text"
    match = LABEL_TEXT.fullmatch(value)
    if match:
        selected = letter(match)
        if selected not in labels:
            return None, "out_of_range"
        exact = unique_text(match[4], choices)
        if exact:
            return (selected, "label_and_exact_option") if exact == selected else (None, "label_text_conflict")
    return None, "review"


def decision(text, prediction, start, end, reason, method):
    return dict(prediction=prediction, support=text[start:end], support_start=start,
                support_end=end, reason=reason, method=method)


def auto(text, choices, truncated, thinking=False):
    """Conservative initial selector, adapted from Gate H's pure extractor."""
    labels_for(choices)
    if not isinstance(text, str):
        raise ValueError("completion must be text")
    end = EOS.search(text)
    end = end.start() if end else len(text)
    close = text.find("</think>", 0, end)
    start = close + len("</think>") if close >= 0 and thinking else 0
    if thinking and close < 0:
        return decision(text, None, max(0, end - 240), end, "no_completed_think_boundary", "automatic_boundary")
    lines = []
    for match in re.finditer(r"[^\r\n]+", text[start:end]):
        value = clean(match[0])
        if value and not re.fullmatch(r"[-=_* ]{3,}", value):
            lines.append((value, start + match.start(), start + match.end()))
    if not lines:
        return decision(text, None, start, end, "empty_answer_region", "automatic_boundary")
    marker_lines = [(i, MARKER.fullmatch(value)) for i, (value, _, _) in enumerate(lines)]
    marker_lines = [(i, m) for i, m in marker_lines if m]
    last = len(lines) - 1
    value, _, z = lines[-1]
    terminal_marker = MARKER.fullmatch(value)
    if terminal_marker:
        value = terminal_marker[1]
    head = last
    if last and MARKER.fullmatch(lines[-2][0]) and not MARKER.fullmatch(lines[-2][0])[1]:
        head = last - 1
    if not terminal_marker:
        value = re.sub(r"^(?:Therefore|Thus|Hence|So)[,:]\s*", "", value, flags=re.I)
        value = re.sub(r"^(?:I\s+(?:choose|select|pick))\s+", "", value, flags=re.I)
    predicted, reason = surface(value, choices)
    if not predicted:
        return None
    for i, m in marker_lines:
        if i >= head or not FINAL.match(lines[i][0]):
            continue
        candidate = m[1] or lines[i + 1][0]
        earlier, _ = surface(candidate, choices)
        if earlier != predicted:
            return None
    if truncated and not terminal_marker and head == last and len(lines) > 1:
        return None
    if head == last and not terminal_marker and last and LABEL_TEXT.fullmatch(lines[-2][0]):
        return None
    return decision(text, predicted, lines[head][1], z, reason, "automatic_terminal")


def extract_record(raw, panel_row, review_id):
    choices = panel_row["choices"]
    labels = list(labels_for(choices))
    if raw["identity"] != panel_row["identity"] or raw["choices"] != choices:
        raise ValueError("raw identity/options differ from verified panel")
    if raw.get("choice_labels") != labels or raw.get("target_gold_loaded") is not False:
        raise ValueError("raw labels or gold isolation differ")
    text, truncated = raw["raw_completion"], raw["truncated"]
    result = auto(text, choices, truncated, thinking=False)
    s2 = extract_mmlupro_s2(text, len(choices))
    # Truncation requires full-text blind review, even if a completed automatic
    # candidate exists. It is not a reason to reject that candidate permanently.
    pending = truncated or not result or result["prediction"] is None or s2["extraction_status"] in ("conflict", "out_of_range")
    prediction = dict(review_id=review_id, rule_version="explicit_final_choice_v1",
        prediction=None if pending else result["prediction"],
        source="pending_review" if pending else "automatic_terminal",
        auto_candidate=result, truncated=truncated, s2=s2, target_gold_loaded=False)
    review = dict(review_id=review_id, choices=choices, choice_labels=labels,
                  completion=text, truncated=truncated) if pending else None
    return prediction, review


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(args):
    panel = read_jsonl(args.panel)
    by_identity = {row["identity"]: row for row in panel}
    if len(by_identity) != len(panel):
        raise ValueError("duplicate panel identity")
    if args.mapping.suffix == ".jsonl":
        mapping = read_jsonl(args.mapping)
    else:
        mapping = json.loads(args.mapping.read_text(encoding="utf-8"))
        if isinstance(mapping, dict):
            mapping = mapping["rows"]
    mapping = list(mapping)
    random.Random(20261110).shuffle(mapping)
    predictions, reviews, private = [], [], []
    seen = set()
    for index, item in enumerate(mapping):
        path = item.get("local_path", item.get("raw_path", item.get("path")))
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        identity, group = item["identity"], item["group_id"]
        if raw["identity"] != identity or raw["group_id"] != group or (identity, group) in seen:
            raise ValueError("raw mapping mismatch or duplicate")
        seen.add((identity, group))
        rid = f"R{index:05d}"
        prediction, review = extract_record(raw, by_identity[identity], rid)
        predictions.append(prediction)
        if review:
            reviews.append(review)
        private.append(dict(review_id=rid, identity=identity, group_id=group, raw_path=str(path),
                            source_index=by_identity[identity]["source_index"]))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output_dir / "initial_predictions.jsonl", predictions)
    write_jsonl(args.output_dir / "blind_review.jsonl", reviews)
    write_jsonl(args.output_dir / "review_mapping.private.jsonl", private)
    print(json.dumps(dict(total=len(predictions), pending_review=len(reviews), target_gold_loaded=False)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
