"""Gold-free terminal extraction and anonymized review projection."""
import re
import unicodedata


MARKER = re.compile(
    r"^(?:(?:the\s+)?(?:final|correct)\s+answer|the\s+answer|answer|最终答案)"
    r"(?:\s+(?:is|would be)\b|\s*[:：]|$)\s*(.*)$", re.I)
FINAL = re.compile(r"^(?:the\s+)?final\s+answer\b|^最终答案", re.I)
EOS = re.compile(r"(?:\s*(?:<\|im_end\|>|<\|endoftext\|>))+\s*$")
LETTER = re.compile(r"(?:option\s+)?(?:\(\s*([A-D])\s*\)|\[\s*([A-D])\s*\]|([A-D]))[.!。]?", re.I)
LABEL_TEXT = re.compile(r"(?:option\s+)?(?:\(([A-D])\)|\[([A-D])\]|([A-D]))(?:\s*[.:：\-–—]\s*|\s+)(.+)", re.I)
BOX = re.compile(r"\\boxed\s*\{(.*)\}[.!。]?")
LATEX_LETTER = re.compile(r"\\(?:text|mathrm|mathbf)\s*\{\s*([A-D])\s*\}", re.I)


def clean(value):
    value = re.sub(r"^\s*#{1,6}\s+", "", value.strip())
    return value.replace("**", "").replace("__", "").strip(" \t\N{GRAVE ACCENT}$")


def norm(value):
    return " ".join(unicodedata.normalize("NFC", clean(value)).split()).rstrip(".。")


def letter(match):
    return next(part.upper() for part in match.groups()[:3] if part)


def unique_text(value, choices):
    letters = [label for label, text in zip("ABCD", choices) if norm(value) == norm(text)]
    return letters[0] if len(letters) == 1 else None


def surface(value, choices):
    value = clean(value)
    boxed = BOX.fullmatch(value)
    if boxed:
        value = clean(boxed[1])
    latex = LATEX_LETTER.fullmatch(value)
    if latex:
        value = latex[1]
    match = LETTER.fullmatch(value)
    if match:
        return letter(match), "letter"
    exact = unique_text(value, choices)
    if exact:
        return exact, "unique_exact_option_text"
    match = LABEL_TEXT.fullmatch(value)
    if match:
        selected = letter(match)
        exact = unique_text(match[4], choices)
        if exact:
            return (selected, "label_and_exact_option") if exact == selected else (None, "label_text_conflict")
    return None, "review"


def decision(text, prediction, start, end, reason, method):
    return dict(prediction=prediction, support=text[start:end], support_start=start,
                support_end=end, reason=reason, method=method)


def auto(text, choices, truncated, thinking):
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
    value, a, z = lines[-1]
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
    # Bare single-letter tails of long, truncated reasoning can be variable names,
    # unfinished bullet points, or the first character of a word.
    if truncated and not terminal_marker and head == last and len(lines) > 1:
        return None
    # An unmarked letter following a list of displayed options needs review.
    if head == last and not terminal_marker and last and LABEL_TEXT.fullmatch(lines[-2][0]):
        return None
    return decision(text, predicted, lines[head][1], z, reason, "automatic_terminal")


def self_test():
    choices = ["a peroxide", "an amine", "water", "ammonia"]
    def pred(t, truncated=False, thinking=False):
        result = auto(t, choices, truncated, thinking)
        return result and result["prediction"]
    assert pred("Final answer: **(B)**<|im_end|>") == "B"
    assert pred("### **Final answer:**\n\n an amine") == "B"
    assert pred("Final answer: B. water") is None
    assert pred("Final answer: A\nFinal answer: B") is None
    assert pred("Final answer: A\nActually, let me reconsider") is None
    assert pred("Final answer: A", True) == "A"
    assert pred("<think>Final answer: B", True, True) is None
    assert pred("<think>Maybe A</think>\nFinal answer: B", True, True) == "B"
