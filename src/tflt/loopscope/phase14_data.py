"""Content-blind orchestration helpers for Phase 14's remote CPU data job.

These functions never log examples. Their errors contain fixed category codes,
not input values. NumPy is imported only by the deterministic splitting helper.
"""

from __future__ import annotations

from collections import defaultdict
import re
import unicodedata


SUBJECTS = frozenset(("physics", "chemistry", "biology"))
REQUIRED_TEXT = ("question", "answer", "reference_answer")
USER_INSTRUCTION = '\n\nSolve the problem and end your response with "Final answer: ...".'


def normalize_text(text):
    if not isinstance(text, str):
        raise ValueError("NON_STRING_NORMALIZATION_INPUT")
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def row_identity(revision, row_number):
    if not isinstance(row_number, int) or row_number < 0:
        raise ValueError("INVALID_ROW_NUMBER")
    return f"megascience:{revision}:train:{row_number}"


def field_failures(row):
    """Independent field flags; insertion order is first-failure order."""
    subject = row.get("subject")
    missing = subject is None or subject == ""
    return {
        "subject_missing": missing,
        "subject_unknown": not missing and subject not in SUBJECTS,
        **{f"{key}_empty_or_nonstring": not nonempty_string(row.get(key))
           for key in REQUIRED_TEXT},
    }


def validate_gpqa_pool(rows, expected_count=448):
    """Validate already-projected identity/question/choices, never extra fields."""
    identities, questions = set(), []
    count = 0
    for row in rows:
        count += 1
        identity = row.get("identity")
        if not isinstance(identity, (str, int)) or isinstance(identity, bool):
            raise ValueError("GPQA_INVALID_IDENTITY")
        if identity in identities:
            raise ValueError("GPQA_DUPLICATE_IDENTITY")
        identities.add(identity)
        question, choices = row.get("question"), row.get("choices")
        if not nonempty_string(question):
            raise ValueError("GPQA_INVALID_QUESTION")
        if not isinstance(choices, list) or len(choices) != 4 or not all(map(nonempty_string, choices)):
            raise ValueError("GPQA_INVALID_CHOICES")
        questions.append(normalize_text(question))
    if count != expected_count:
        raise ValueError("GPQA_COUNT_MISMATCH")
    return questions, {"rows": count, "unique_identities": len(identities),
                       "unique_normalized_questions": len(set(questions)),
                       "all_questions_nonempty": True, "all_choices_four_nonempty": True}


class GPQAMatcher:
    """Aho–Corasick exact substring matcher over normalized complete questions."""

    def __init__(self, normalized_questions):
        from collections import deque
        self.questions = set(normalized_questions)
        if not self.questions or any(not q for q in self.questions):
            raise ValueError("GPQA_EMPTY_PATTERN_SET")
        self.edges, self.failure, self.terminal = [{}], [0], [False]
        for question in sorted(self.questions):
            state = 0
            for char in question:
                if char not in self.edges[state]:
                    self.edges[state][char] = len(self.edges)
                    self.edges.append({})
                    self.failure.append(0)
                    self.terminal.append(False)
                state = self.edges[state][char]
            self.terminal[state] = True
        queue = deque(self.edges[0].values())
        while queue:
            state = queue.popleft()
            for char, child in self.edges[state].items():
                queue.append(child)
                fallback = self.failure[state]
                while fallback and char not in self.edges[fallback]:
                    fallback = self.failure[fallback]
                self.failure[child] = self.edges[fallback].get(char, 0)
                self.terminal[child] |= self.terminal[self.failure[child]]

    def contains(self, normalized_text):
        state = 0
        for char in normalized_text:
            while state and char not in self.edges[state]:
                state = self.failure[state]
            state = self.edges[state].get(char, 0)
            if self.terminal[state]:
                return True
        return False

    def matches(self, row):
        texts = {key: normalize_text(row[key]) if isinstance(row.get(key), str) else ""
                 for key in REQUIRED_TEXT}
        return {"gpqa_question_exact": texts["question"] in self.questions,
                **{f"gpqa_contains_{key}": self.contains(texts[key]) for key in REQUIRED_TEXT}}


class ExactDeduplicator:
    """Streaming earliest-row retention; call in strictly increasing row order."""

    def __init__(self):
        self.seen = {}
        self.duplicates = 0
        self.multiple_answers = set()
        self.last_row_number = -1

    def add(self, row):
        number = row["row_number"]
        if number <= self.last_row_number:
            raise ValueError("NONINCREASING_SOURCE_ROW_ORDER")
        self.last_row_number = number
        question = normalize_text(row["question"])
        answer = (row["answer"], row["reference_answer"])
        if question in self.seen:
            self.duplicates += 1
            if answer != self.seen[question]:
                self.multiple_answers.add(question)
            return False
        self.seen[question] = answer
        return True

    def summary(self):
        return {"unique_questions": len(self.seen), "duplicate_rows": self.duplicates,
                "multiple_answer_groups": len(self.multiple_answers)}


def render_messages(row):
    if any(not nonempty_string(row.get(key)) for key in REQUIRED_TEXT):
        raise ValueError("INVALID_RENDER_FIELDS")
    return [{"role": "user", "content": row["question"] + USER_INSTRUCTION},
            {"role": "assistant", "content": row["answer"] + "\n\nFinal answer: " + row["reference_answer"].strip()}]


def tokenize_record(tokenizer, row):
    """Use actual chat boundaries, mask prompt and trailing template whitespace.

    Labels are unshifted HF causal-LM labels. The predicted target at position j
    is labels[j], consumed by logits[j-1]; the first assistant token is included.
    No truncation, padding, added thinking flag, or cross-example packing occurs.
    """
    messages = render_messages(row)
    prefix = tokenizer.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True)
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    expected_start = prefix + messages[1]["content"]
    eos, eos_id = tokenizer.eos_token, tokenizer.eos_token_id
    if not isinstance(eos, str) or not eos or not isinstance(eos_id, int):
        raise ValueError("TOKENIZER_TERMINATOR_UNAVAILABLE")
    if not rendered.startswith(expected_start + eos):
        raise ValueError("CHAT_ASSISTANT_BOUNDARY_MISMATCH")
    trailing = rendered[len(expected_start + eos):]
    if trailing.strip():
        raise ValueError("CHAT_NONWHITESPACE_AFTER_TERMINATOR")
    ids = list(tokenizer.encode(rendered, add_special_tokens=False))
    prefix_ids = list(tokenizer.encode(prefix, add_special_tokens=False))
    trailing_ids = list(tokenizer.encode(trailing, add_special_tokens=False))
    start, end = len(prefix_ids), len(ids) - len(trailing_ids)
    if start < 1 or end <= start or ids[:start] != prefix_ids:
        raise ValueError("CHAT_TOKEN_PREFIX_BOUNDARY_MISMATCH")
    if ids[end - 1] != eos_id or (trailing_ids and ids[end:] != trailing_ids):
        raise ValueError("CHAT_TOKEN_TERMINATOR_BOUNDARY_MISMATCH")
    labels = [-100] * len(ids)
    labels[start:end] = ids[start:end]
    return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids),
            "prompt_tokens": start, "supervised_end": end,
            "supervised_tokens": end - start, "total_tokens": len(ids)}


def _stratum(row):
    source = row.get("source")
    if source is not None and not isinstance(source, str):
        raise ValueError("INVALID_SOURCE_TYPE")
    return (row["subject"], source)


def _stratum_sort(key):
    return (key[0], "" if key[1] is None else key[1], key[1] is not None)


def stratified_split(records, dev_size=1500, split_seed=1400, train_seed=1401):
    """Largest remainders, then singleton-to-train deviation without refilling."""
    import numpy as np
    if dev_size < 0 or dev_size >= len(records):
        raise ValueError("INVALID_DEV_SIZE")
    ordered = sorted(records, key=lambda row: row["row_number"])
    if len({row["id"] for row in ordered}) != len(ordered):
        raise ValueError("DUPLICATE_SPLIT_IDENTITY")
    groups = defaultdict(list)
    for row in ordered:
        groups[_stratum(row)].append(row)
    keys = sorted(groups, key=_stratum_sort)
    total = len(ordered)
    allocations = {key: len(groups[key]) * dev_size // total for key in keys}
    remainder_order = sorted(keys, key=lambda key: (-(len(groups[key]) * dev_size % total), _stratum_sort(key)))
    for key in remainder_order[:dev_size - sum(allocations.values())]:
        allocations[key] += 1
    rng = np.random.Generator(np.random.PCG64(split_seed))
    train, dev, strata = [], [], []
    for key in keys:
        group = groups[key]
        requested = allocations[key]
        count = 0 if len(group) == 1 else requested
        permutation = rng.permutation(len(group))
        chosen = set(int(value) for value in permutation[:count])
        dev.extend(row for index, row in enumerate(group) if index in chosen)
        train.extend(row for index, row in enumerate(group) if index not in chosen)
        strata.append({"subject": key[0], "source": key[1], "eligible": len(group),
                       "proportional_dev": requested, "dev": count,
                       "singleton_dev_reduction": requested - count})
    train.sort(key=lambda row: row["row_number"])
    dev.sort(key=lambda row: row["row_number"])
    rng_train = np.random.Generator(np.random.PCG64(train_seed))
    train = [train[int(index)] for index in rng_train.permutation(len(train))]
    summary = {"eligible": total, "requested_dev": dev_size, "actual_dev": len(dev),
               "actual_train": len(train), "dev_shortfall_singletons": dev_size - len(dev),
               "split_seed": split_seed, "train_order_seed": train_seed,
               "rng": "numpy.random.Generator(PCG64)", "strata": strata}
    return train, dev, summary


def budget_prefix(train, target=32_000_000):
    if target <= 0:
        raise ValueError("INVALID_TOKEN_TARGET")
    prefix, supervised, total = [], 0, 0
    for row in train:
        if supervised >= target:
            break
        if row["supervised_tokens"] <= 0 or row["total_tokens"] < row["supervised_tokens"]:
            raise ValueError("INVALID_TOKEN_COUNTS")
        prefix.append(row)
        supervised += row["supervised_tokens"]
        total += row["total_tokens"]
    return prefix, {"target_supervised_tokens": target, "samples": len(prefix),
                    "supervised_tokens": supervised, "total_tokens": total,
                    "target_reached": supervised >= target,
                    "overshoot_tokens": max(0, supervised - target),
                    "last_sample_supervised_tokens": prefix[-1]["supervised_tokens"] if prefix else 0,
                    "at_most_one_pass": True, "planning_candidate_only": True}
