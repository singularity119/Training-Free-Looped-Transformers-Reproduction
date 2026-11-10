"""AIME integer EM and SuperGPQA two-view blind parsing, version 1.

Only inspected, owned scalar parsers execute here. This bounded subprocess is
not a sandbox for candidate code. There is no data loading, model inference,
source import/eval, or gold access in extraction.

AIME: the last braced boxed answer and all explicitly marked Answer lines must
agree as one integer in 0..999. Earlier boxes are intermediate values. A damaged
last box is not rescued. Integer signs, decimals and fractions are not accepted.

SuperGPQA primary: explicit Answer/final-answer clauses, the last braced box,
or a standalone terminal label; canonical labels/text must agree. Plain prose
letters and unmarked option-text occurrences are never searched. Normalization
for primary option text is HTML-unescape, NFKC, whitespace-collapse, casefold,
then one final period. The author control deliberately keeps the author's
different last-line/full-response, case, text and five-shot-prefix behavior.
"""
from __future__ import annotations

import html
import multiprocessing as mp
import re
import signal
import sys
import time
import unicodedata

RULE_VERSION = "loopscope.phase12.followup.knowledge.v1"
AUTHOR_REVISION = "e31e8bf3e7089aef808be5ddecafd4538dee6e41"
AUTHOR_REGEX_SECONDS = 5.0
AUTHOR_OUTER_SECONDS = 125.0  # five-shot: at most 24 searches * 5s + startup
PRIMARY_OUTER_SECONDS = 5.0
AUTHOR_MODE = "five-shot"
MEMORY_BYTES = 512 * 1024 * 1024
_AUTHOR_EVENTS = []


def _decision(status, kind=None, value=None, **extra):
    return {"extraction_status": status, "kind": kind, "value": value, **extra}


def _last_box(raw):
    matches = list(re.finditer(r"\\boxed\s*", raw))
    if not matches:
        return None, None
    token = matches[-1]
    if token.end() == len(raw) or raw[token.end()] != "{":
        return None, "malformed_final_box"
    depth = 1
    for end in range(token.end() + 1, len(raw)):
        depth += (raw[end] == "{") - (raw[end] == "}")
        if depth == 0:
            return {"payload": raw[token.end() + 1:end], "span": [token.start(), end + 1],
                    "marker": "last_boxed"}, None
    return None, "malformed_final_box"


def _unwrap(payload, *, strip_parentheses=True):
    value = payload.strip()
    if value.endswith("."):
        value = value[:-1].rstrip()
    while True:
        previous = value
        pairs = [("**", "**"), ("$", "$")]
        if strip_parentheses:
            pairs.extend([("(", ")"), ("[", "]")])
        for left, right in pairs:
            if value.startswith(left) and value.endswith(right) and len(value) > len(left) + len(right):
                value = value[len(left):-len(right)].strip()
        match = re.fullmatch(r"\\(?:boxed|text|mathrm|mathbf)\s*\{(.*)\}", value, re.DOTALL)
        if match:
            # Only peel one complete enclosing LaTeX group, never two boxes.
            depth = 0
            complete = True
            interior = match[1]
            for char in interior:
                depth += (char == "{") - (char == "}")
                if depth < 0:
                    complete = False
            if complete and depth == 0:
                value = interior.strip()
        if value == previous:
            return value


def _answer_lines(raw):
    header = r"(?:\*\*)?(?:Final[ \t]+)?Answer(?:\*\*)?[ \t]*:(?:\*\*)?[ \t]*"
    result = []
    for line in re.finditer(r"^[ \t]*" + header + r"[^\n]*$", raw, re.IGNORECASE | re.MULTILINE):
        markers = list(re.finditer(r"(?<!\w)" + header, line[0], re.IGNORECASE))
        for index, marker in enumerate(markers):
            end = markers[index + 1].start() if index + 1 < len(markers) else len(line[0])
            result.append({"payload": line[0][marker.end():end].strip(),
                           "span": [line.start() + marker.start(), line.start() + end],
                           "marker": "answer_line"})
    return result


def _integer(payload):
    value = _unwrap(payload)
    if not re.fullmatch(r"[0-9]+", value):
        return _decision("invalid_integer", "integer")
    significant = value.lstrip("0") or "0"
    if len(significant) > 3:
        return _decision("out_of_domain", "integer")
    return _decision("ok", "integer", int(significant))


def _consensus(candidates, parser):
    if not candidates:
        return _decision("no_explicit_final", final_candidates=[])
    parsed = [{**candidate, "decision": parser(candidate["payload"])} for candidate in candidates]
    identities = {(p["decision"]["extraction_status"], p["decision"]["kind"], p["decision"]["value"])
                  for p in parsed}
    if len(identities) > 1:
        return _decision("ambiguous_final", final_candidates=parsed)
    return {**parsed[-1]["decision"], "final_candidates": parsed}


def _aime_primary(raw):
    boxed, error = _last_box(raw)
    if error:
        return _decision(error, "integer")
    candidates = _answer_lines(raw)
    if boxed:
        candidates.append(boxed)
    return _consensus(candidates, _integer)


def _normalize_text(value):
    value = " ".join(unicodedata.normalize("NFKC", html.unescape(value)).casefold().split())
    return value[:-1].rstrip() if value.endswith(".") else value


def _options(row):
    options = row["options"]
    if not isinstance(options, list) or not 4 <= len(options) <= 10 or not all(isinstance(x, str) for x in options):
        raise ValueError("SuperGPQA requires 4..10 source-order option strings")
    labels = list("ABCDEFGHIJ"[:len(options)])
    if row.get("answer_spec", {}).get("legal_labels", labels) != labels:
        raise ValueError("SuperGPQA answer domain differs from source option count")
    return options, labels


def _super_payload(payload, options, labels):
    value = _unwrap(payload)
    letter = re.fullmatch(r"([A-Ja-j])", value)
    label_text = re.fullmatch(r"(?:\(([A-Ja-j])\)|\[([A-Ja-j])\]|([A-Ja-j])[).:])\s+(.+)", value)
    if letter or label_text:
        label = (letter[1] if letter else next(x for x in label_text.groups()[:3] if x)).upper()
        if label not in labels:
            return _decision("out_of_domain", "option")
        if label_text and _normalize_text(label_text[4]) != _normalize_text(options[labels.index(label)]):
            return _decision("inconsistent_label_text", "option")
        return _decision("ok", "option", label)
    # Parentheses may belong to native option text (129 source rows have such
    # options). Preserve exact normalized content before peeling presentation.
    for text_value in (payload, _unwrap(payload, strip_parentheses=False)):
        normalized = _normalize_text(text_value)
        matches = [labels[index] for index, text in enumerate(options) if _normalize_text(text) == normalized]
        if len(matches) == 1:
            return _decision("ok", "option", matches[0])
        if len(matches) > 1:
            return _decision("ambiguous_option_text", "option")
    return _decision("invalid_answer", "option")


def _super_primary(row, raw):
    options, labels = _options(row)
    boxed, error = _last_box(raw)
    if error:
        return _decision(error, "option")
    candidates = _answer_lines(raw)
    # Declarative final commitments may follow reasoning on the same line.
    marker = r"(?<!\w)(?:the\s+)?(?:(?:final|correct|best)\s+)?(?:answer|option)\s+is\s*:?\s*"
    for match in re.finditer(marker + r"([^\n]*?)(?=(?:\s+" + marker + r")|$)",
                             raw, re.IGNORECASE | re.MULTILINE):
        candidates.append({"payload": match[1], "span": list(match.span()), "marker": "answer_is_clause"})
    if boxed:
        candidates.append(boxed)
    terminal = raw.rstrip().split("\n")[-1].strip()
    if re.fullmatch(r"[A-Ja-j]", _unwrap(terminal)):
        candidates.append({"payload": terminal, "span": [len(raw.rstrip()) - len(terminal), len(raw.rstrip())],
                           "marker": "standalone_terminal_label"})
    return _consensus(candidates, lambda payload: _super_payload(payload, options, labels))


class _RegexTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise _RegexTimeout()


def _author_safe_regex_search(pattern, text, flags=0, *, _seconds=AUTHOR_REGEX_SECONDS):
    """Equivalent owned POSIX wrapper for timeout-decorator 0.5.0's 5s alarm.

    Like the inspected source, a timeout/error inside re.search returns None and
    parsing proceeds to the next pattern. Diagnostic counters do not change its
    return value. It runs only in the subprocess main thread.
    """
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, _seconds)
    try:
        return re.search(pattern, text, flags)
    except _RegexTimeout:
        _AUTHOR_EVENTS.append("regex_timeout")
        return None
    except Exception as exc:
        _AUTHOR_EVENTS.append("regex_error:" + type(exc).__name__)
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)


# BEGIN INSPECTED AUTHOR SCALAR FUNCTIONS
# The two function ASTs below are copied from eval/eval.py at AUTHOR_REVISION.
# Only function names / references to safe_regex_search are namespaced. No
# author imports or top-level statements are evaluated. Tests compare the ASTs.
def _author_extract_option_labels(text, options='ABCDEFGHIJ'):
    if not isinstance(text, str) or not isinstance(options, str):
        return 'error'
    text = text.rstrip()
    last_line = text.split('\n')[-1]
    option_str = ''.join([chr(65 + i) for i in range(len(options))]) if options else 'ABCDEFGHIJ'
    patterns = [f'[Tt]he\\s+(?:\\w+\\s+)?(?:answer|option)(?:\\w+\\s+)?\\s+is?:?\\s*(?:[\\*\\$\\{{(\\[\\\\(]*?(?:(?:\\\\boxed|\\\\mathbf|\\\\mathrm|\\\\text){{)?)*\\s*([{option_str}])(?:\\\\?\\}}?\\$?\\)?\\]?\\}}?)*(?:[\\s:\\.\\*)]|$)', f'(?i:Answer)[\\*\\s]*:\\s*(?:[\\*\\$\\{{(\\[\\\\(]*?(?:(?:\\\\boxed|\\\\mathbf|\\\\mathrm|\\\\text){{)?)*\\s*([{option_str}])(?:\\\\?\\}}?\\$?\\)?\\]?\\}}?)*(?:[\\s:\\.\\*)]|$)', f'^[^\\w\r\n]*(?:[\\*\\$\\{{(\\[\\\\(]*?(?:(?:\\\\boxed|\\\\mathbf|\\\\mathrm|\\\\text){{)?)*\\s*([{option_str}])(?:\\\\?\\}}?\\$?\\)?\\]?\\}}?)*(?:[\\s:\\.\\*)]|$)']
    for pattern in patterns:
        match = _author_safe_regex_search(pattern, last_line, re.IGNORECASE)
        if match:
            return match.group(1)
    for pattern in patterns:
        match = _author_safe_regex_search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1)
    return None

def _author_extract_option_content(text, options_content=None):
    if not isinstance(text, str) or not isinstance(options_content, list):
        return 'error'
    escaped_options_content = [re.escape(option_content) for option_content in options_content]
    escaped_options_content_str = '|'.join(escaped_options_content)
    text = text.rstrip()
    last_line = text.split('\n')[-1]
    patterns = [f'[Tt]he\\s+(?:\\w+\\s+)?(?:answer|option)(?:\\w+\\s+)?\\s+is:?\\s*(?:[\\*\\$\\{{\\(\\[\\\\(]*?(?:(?:\\\\boxed|\\\\mathbf|\\\\mathrm|\\\\text){{)?)*\\s*({escaped_options_content_str})(?:\\\\?\\}}?\\$?\\)?\\]?\\}}?)*(?:[\\s:\\.\\*)]|$)', f'(?i:Answer)\\s*(?:[\\*\\$\\{{\\(\\[\\\\(]*?(?:(?:\\\\boxed|\\\\mathbf|\\\\mathrm|\\\\text){{)?)*\\s*({escaped_options_content_str})(?:\\\\?\\}}?\\$?\\)?\\]?\\}}?)*(?:[\\s:\\.\\*)]|$)', f'^[^\\w\r\n]*(?:[\\*\\$\\{{\\(\\[\\\\(]*?(?:(?:\\\\boxed|\\\\mathbf|\\\\mathrm|\\\\text){{)?)*\\s*({escaped_options_content_str})(?:\\\\?\\}}?\\$?\\)?\\]?\\}}?)*(?:[\\s:\\.\\*)]|$)']
    for pattern in patterns:
        match = _author_safe_regex_search(pattern, last_line)
        if match:
            if match.group(1) in escaped_options_content:
                return options_content[escaped_options_content.index(match.group(1))]
            else:
                return match.group(1)
    for pattern in patterns:
        match = _author_safe_regex_search(pattern, text)
        if match:
            if match.group(1) in escaped_options_content:
                return options_content[escaped_options_content.index(match.group(1))]
            else:
                return match.group(1)
    return None
# END INSPECTED AUTHOR SCALAR FUNCTIONS


def _super_author(row, raw):
    options, _ = _options(row)
    _AUTHOR_EVENTS.clear()
    prefix = raw.split("Question:")[0]
    predict = _author_extract_option_labels(prefix, "ABCDEFGHIJ")
    route = "five_shot_prefix_labels"
    if predict is None:
        content = _author_extract_option_content(prefix, options)
        predict = chr(options.index(content) + 65) if content else None
        route = "five_shot_prefix_text"
    if predict is None:
        predict = _author_extract_option_labels(raw, "ABCDEFGHIJ")
        route = "full_response_labels"
        if predict is None:
            content = _author_extract_option_content(raw, options)
            predict = chr(options.index(content) + 65) if content else None
            route = "full_response_text"
    return _decision("no_author_match" if predict is None else "author_error" if predict == "error" else "ok",
                     "option", predict, author_revision=AUTHOR_REVISION, mode=AUTHOR_MODE,
                     route=route, regex_timeout_count=_AUTHOR_EVENTS.count("regex_timeout"),
                     regex_error_count=sum(event.startswith("regex_error:") for event in _AUTHOR_EVENTS),
                     regex_events=list(_AUTHOR_EVENTS), per_regex_timeout_seconds=AUTHOR_REGEX_SECONDS)


def _worker(connection, kind, row, raw):
    from .phase12_parser_resources import snapshot, failure
    before = snapshot()
    limits = {"cpu_seconds": int(AUTHOR_OUTER_SECONDS) + 1, "address_space_bytes": None,
              "isolation": "bounded_owned_parser_process_not_candidate_code_sandbox"}
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (limits["cpu_seconds"], limits["cpu_seconds"]))
        # Darwin does not provide a useful RLIMIT_AS guarantee. Do not claim one.
        if sys.platform.startswith("linux"):
            resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
            limits["address_space_bytes"] = MEMORY_BYTES
        if kind == "aime":
            decision = _aime_primary(raw)
        elif kind == "super_primary":
            decision = _super_primary(row, raw)
        elif kind == "super_author":
            decision = _super_author(row, raw)
        else:
            raise ValueError("unknown parser")
        connection.send({**decision, "process_limits": limits})
    except Exception as exc:
        connection.send(_decision("PARSER_ERROR", error_type=type(exc).__name__, process_limits=limits,
                                  parser_diagnostics=failure(before)))
    finally:
        connection.close()


def _bounded(kind, row, raw, seconds, *, worker=_worker):
    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=worker, args=(sender, kind, row, raw))
    deadline = time.monotonic() + seconds
    process.start()
    sender.close()
    try:
        if receiver.poll(max(0, deadline - time.monotonic())):
            try:
                result = receiver.recv()
            except EOFError:
                result = _decision("PARSER_ERROR", worker_exitcode=process.exitcode)
        else:
            result = _decision("OUTER_TIMEOUT")
        process.join(max(0, deadline - time.monotonic()))
        if process.is_alive():
            process.terminate()
            process.join()
        return {**result, "outer_timeout_seconds": seconds}
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        receiver.close()
        process.close()


def _divergence(primary, control):
    left = (primary["extraction_status"], primary["value"])
    right = (control["extraction_status"], control["value"])
    if left == right:
        return None
    if primary["extraction_status"] == "ambiguous_final":
        return "primary_conflicting_final_commitments_author_selects_by_fallback_order"
    if control["value"] and isinstance(control["value"], str) and control["value"].islower():
        return "author_preserves_captured_label_case"
    if primary["extraction_status"] == "out_of_domain":
        return "primary_per_item_legal_domain_author_global_A_J"
    if primary["extraction_status"] == "no_explicit_final" and control["extraction_status"] == "ok":
        return "author_fulltext_or_line_prefix_fallback_without_explicit_final"
    return "different_explicit_final_and_author_fallback_rules"


def extract(benchmark, row, raw):
    """Blind, bounded extraction. No target value is accepted by this API."""
    if not isinstance(raw, str):
        raise TypeError("completion must be a string; engineering missing work needs its own record")
    if benchmark == "aime2025":
        return {"rule_version": RULE_VERSION, **_bounded("aime", {}, raw, PRIMARY_OUTER_SECONDS)}
    if benchmark != "supergpqa":
        raise ValueError("unsupported knowledge benchmark: " + str(benchmark))
    _options(row)
    primary = _bounded("super_primary", row, raw, PRIMARY_OUTER_SECONDS)
    author = _bounded("super_author", row, raw, AUTHOR_OUTER_SECONDS)
    return {"rule_version": RULE_VERSION, "extraction_status": primary["extraction_status"],
            "primary": primary, "author_control": author,
            "divergence_reason": _divergence(primary, author),
            "author_control_mode": AUTHOR_MODE, "author_code_revision": AUTHOR_REVISION}


def _score_one(decision, target):
    status = decision["extraction_status"]
    if status in {"PARSER_ERROR", "ENVIRONMENT_ERROR", "engineering_failure"}:
        return {"score_status": "ENGINEERING_ERROR", "correct": None, "extraction_status": status}
    if status != "ok":
        return {"score_status": "EXTRACTION_FAILURE", "correct": False, "extraction_status": status}
    return {"score_status": "COMPARED", "correct": decision["value"] == target,
            "extraction_status": status}


def score(benchmark, decision, target, row):
    """Join sealed blind decisions with native targets; never change a decision."""
    if benchmark == "aime2025":
        native = target.get("canonical_answer") if isinstance(target, dict) else target
        gold = _integer(str(native))
        if gold["extraction_status"] != "ok":
            raise ValueError("AIME scoring requires the prepared integer canonical_answer")
        return _score_one(decision, gold["value"])
    if benchmark != "supergpqa":
        raise ValueError("unsupported knowledge benchmark")
    _, labels = _options(row)
    gold = target.get("answer_letter") if isinstance(target, dict) else target
    if gold not in labels:
        raise ValueError("SuperGPQA source answer_letter is outside the source option domain")
    primary = _score_one(decision["primary"], gold)
    control = _score_one(decision["author_control"], gold)
    return {**primary, "primary": primary, "author_control": control,
            "author_control_correct": control["correct"], "author_control_score_status": control["score_status"],
            "divergence_reason": decision["divergence_reason"]}
