"""Gate E gold-free extraction and descriptive scoring after prediction seal.

Semantic v1 preserves historical automatic screening AND anonymous semantic
review. Pending review is never silently relabelled as an unresolved answer.
"""
from collections import Counter, defaultdict
import csv
import html
import json
from pathlib import Path
import re
import unicodedata

def norm(s):
    s = unicodedata.normalize('NFKC', html.unescape(s))
    s = s.replace('**', '').replace('__', '').replace('`', '').replace('$', '')
    s = ''.join(ch for ch in s if unicodedata.category(ch) not in ['So', 'Cf'] and ch != '\ufe0f')
    s = re.sub(r'\\boxed\{([^{}]+)\}', r'\1', s)
    s = re.sub(r'\\text\{([^{}]+)\}', r'\1', s)
    s = re.sub(r'^\s*[#>*•-]+\s*', '', s)
    return ' '.join(s.split()).strip()

def clean(s):
    return norm(s).strip(' .,!;:。！；，').strip()

def parse_payload(payload, options, literal):
    p = clean(payload)
    if literal:
        if p.casefold() in ['true', 'false']:
            return {'value': p.capitalize(), 'mechanism': 'literal_typography'}
        return {'value': None, 'mechanism': 'unmapped_literal'}
    labels = {o['label'] for o in options}
    texts = defaultdict(list)
    for o in options:
        texts[clean(o['text']).casefold()].append(o['label'])
    m = re.match(r'^\(?([A-Z])\)?(?=$|[\s.:)\-])(?:[).:]\s*|\s+|$)(.*)$', p)
    if m and m[1] in labels:
        label, rest = m[1], clean(m[2]).lstrip('-: ').strip()
        if not rest:
            return {'value': label, 'mechanism': 'bare_or_parenthesized_letter'}
        matches = texts.get(rest.casefold(), [])
        if label in matches:
            return {'value': label, 'mechanism': 'letter_and_matching_option_text'}
        if matches:
            return {'value': None, 'conflict_values': [label]+matches, 'mechanism': 'letter_text_conflict'}
        return {'value': None, 'leading_letter': label, 'mechanism': 'letter_with_unmapped_commentary'}
    matches = texts.get(p.casefold(), [])
    if len(matches) == 1:
        return {'value': matches[0], 'mechanism': 'exact_option_text'}
    return {'value': None, 'mechanism': 'unmapped_payload'}

def candidates(text, options, literal):
    lines = text.splitlines()
    nonempty = [i for i, line in enumerate(lines) if line.strip()]
    if not nonempty:
        return []
    last = nonempty[-1]
    paragraph_start = last
    while paragraph_start > 0 and lines[paragraph_start-1].strip():
        paragraph_start -= 1
    result = []
    for i, line in enumerate(lines):
        n = norm(line)
        marker = re.match(r'^(?:final\s+answer\s*[:：]|answer\s*[:：]|so\s+the\s+answer\s+is\s+)(.*)$', n, re.I)
        if not marker:
            marker = re.search(r'\bSo the answer is\s+(.+)$', n)
        if not marker and i >= paragraph_start:
            marker = re.match(r'^(?:(?:therefore|thus|so)[,:]?\s+)?(?:the\s+)?(?:correct\s+|final\s+)?answer\s+is\s*[:：]?\s*(.*)$', n, re.I)
        if marker:
            payload, evidence = marker[1], 'explicit_answer_marker'
        elif i == last:
            payload, evidence = n, 'standalone_last_line'
            parsed = parse_payload(payload, options, literal)
            if parsed.get('value') is None:
                continue
        else:
            continue
        result.append({'line_number': i+1, 'line': line, 'payload': payload,
                       'evidence': evidence, **parse_payload(payload, options, literal)})
    return result


def answer_options(panel):
    if panel["task"] == "boolean_expressions":
        return [], ["True", "False"]
    spec = panel.get("answer_spec", {})
    options = spec.get("options")
    if not options:
        texts = panel.get("options", panel.get("choices", []))
        labels = panel.get("choice_labels", spec.get("labels", list("ABCD")))
        options = [dict(label=a, text=b) for a, b in zip(labels, texts)]
    if not options:
        raise ValueError("missing exact answer options")
    return options, [o["label"] for o in options]


def extract(record, panel):
    text = record["generated_text"]
    options, domain = answer_options(panel)
    if panel["benchmark"] in ("mmlu_pro", "gpqa_main"):
        match = re.fullmatch(r"Final answer: \(([A-Z])\)", text.rstrip().split("\n")[-1])
        value = match[1] if match and match[1] in domain else None
        return dict(prediction=value, method="strict_B_terminal_v1", needs_review=False)
    cs = candidates(text, options, panel["task"] == "boolean_expressions")
    last = max((i + 1 for i, line in enumerate(text.splitlines()) if line.strip()), default=0)
    values = {c["value"] for c in cs if c.get("value")}
    tail = [c for c in cs if c["line_number"] == last and c.get("value")]
    safe = not record["truncated"] and len(values) == 1 and tail and all(c.get("value") for c in cs)
    if safe:
        return dict(prediction=tail[-1]["value"], method="automatic_terminal", needs_review=False)
    return dict(prediction=None, method="pending_anonymous_semantic_review", needs_review=True)


def prepare_predictions(records, panel, configurations):
    panel_by_id = {r["identity"]: r for r in panel}
    names = [g["name"] for g in configurations]
    expected = {(name, identity) for name in names for identity in panel_by_id}
    found, predictions, reviews = set(), [], []
    for record in records:
        key = (record["config_name"], record["identity"])
        if key not in expected or key in found:
            raise ValueError("unknown or duplicate prediction pair")
        found.add(key)
        p = panel_by_id[key[1]]
        result = extract(record, p)
        review_id = f"E{len(predictions):06d}"
        predictions.append(dict(identity=key[1], config_name=key[0], benchmark=p["benchmark"],
                                task=p["task"], truncated=bool(record["truncated"]),
                                review_id=review_id, **result))
        if result["needs_review"]:
            options, domain = answer_options(p)
            reviews.append(dict(review_id=review_id, text=record["generated_text"],
                                options=options, answer_domain=domain,
                                truncated=bool(record["truncated"])))
    if found != expected:
        raise ValueError(f"incomplete window: {len(found)}/{len(expected)}")
    return predictions, reviews


def resolve_reviews(predictions, reviews, decisions):
    required = {r["review_id"]: r for r in reviews}
    if set(decisions) != set(required):
        raise ValueError("all and only pending anonymous reviews require decisions")
    out = []
    for p in predictions:
        p = dict(p)
        if p["needs_review"]:
            decision = decisions[p["review_id"]]
            if decision["prediction"] is not None and decision["prediction"] not in required[p["review_id"]]["answer_domain"]:
                raise ValueError("review answer outside legal domain")
            if not decision.get("reason") or not decision.get("evidence"):
                raise ValueError("review must record terminal-context evidence and reason")
            p.update(prediction=decision["prediction"], method="anonymous_semantic_review",
                     needs_review=False, review_reason=decision["reason"], review_evidence=decision["evidence"])
        out.append(p)
    return out


def score_sealed(predictions, gold_by_identity, configurations):
    """Call only AFTER persisting the complete gold-free prediction seal."""
    if any(p["needs_review"] for p in predictions):
        raise ValueError("pending review cannot be scored")
    rows = []
    for p in predictions:
        target = gold_by_identity[p["identity"]]
        value = p["prediction"]
        rows.append(dict(p, gold=target, outcome="U" if value is None else ("C" if value == target else "W")))
    paired = {(r["config_name"], r["identity"]): r for r in rows}
    config_by_name = {g["name"]: g for g in configurations}
    for row in rows:
        g = config_by_name[row["config_name"]]
        native = paired["Native", row["identity"]]["outcome"]
        row["native_outcome"] = native
        row["correctness_change_vs_native"] = int(row["outcome"] == "C") - int(native == "C")
        if g["k"]:
            reference = paired[f"LoopK{g['k']}", row["identity"]]["outcome"]
            row["same_K_loop_outcome"] = reference
            row["correctness_change_vs_same_K_loop"] = int(row["outcome"] == "C") - int(reference == "C")
    groups = [g["name"] for g in configurations]
    summaries = []
    for group in groups:
        subset = [r for r in rows if r["config_name"] == group]
        for scope in ["overall_micro", "mmlu_pro", "gpqa_main", "logiqa2", "bbh"] + sorted({r["task"] for r in subset if r["benchmark"] == "bbh"}):
            chosen = [r for r in subset if scope == "overall_micro" or r["benchmark"] == scope or r["task"] == scope]
            c = Counter(r["outcome"] for r in chosen)
            summaries.append(dict(config_name=group, scope=scope, n=len(chosen), C=c["C"], W=c["W"], U=c["U"],
                                  accuracy=100*c["C"]/len(chosen), truncated=sum(r["truncated"] for r in chosen)))
    lookup = {(s["config_name"], s["scope"]): s for s in summaries}
    for s in summaries:
        g = next(g for g in configurations if g["name"] == s["config_name"])
        s["delta_native_pp"] = s["accuracy"] - lookup["Native", s["scope"]]["accuracy"]
        ref = f"LoopK{g['k']}" if g["k"] else None
        s["delta_same_K_loop_pp"] = s["accuracy"] - lookup[ref, s["scope"]]["accuracy"] if ref else None
    return rows, summaries


def write_score_tables(output_dir, rows, summaries):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, values in (("per_question", rows), ("summary", summaries)):
        with (output / (name + ".jsonl")).open("x") as f:
            for value in values:
                f.write(json.dumps(value, ensure_ascii=False) + "\n")
        fields = list(dict.fromkeys(k for value in values for k in value))
        with (output / (name + ".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(values)
    lines = ["# Gate E 单窗口描述性评测", "", "固定分母；U 保留分母。BBH 四任务各64，聚合准确率等于任务等权平均。",
             "overall_micro 为2143题微平均，不代表四bench等权；无新增显著性检验。",
             "窗口由用户预指定，不改变历史 D ABSTAIN。", "",
             "|配置|范围|N|C|W|U|准确率%|相对Native pp|", "|---|---|---:|---:|---:|---:|---:|---:|"]
    lines += [f"|{s['config_name']}|{s['scope']}|{s['n']}|{s['C']}|{s['W']}|{s['U']}|{s['accuracy']:.3f}|{s['delta_native_pp']:+.3f}|" for s in summaries]
    with (output / "REPORT.md").open("x") as f:
        f.write("\n".join(lines) + "\n")

