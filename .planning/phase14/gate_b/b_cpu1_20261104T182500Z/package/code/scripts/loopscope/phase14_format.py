#!/usr/bin/env python3
"""Cloud CPU-only Gate B format aggregates and diagnostic segment sidecar.

Never print row text, token IDs or per-row errors. Accepted Gate A tokens and
masks remain authoritative; offsets only label diagnostic segments.
"""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import sys
import time

TOKENIZER = None
CORE = None
MARKER = re.compile(r"Final answer\s*:", re.IGNORECASE)


def initialize(tokenizer_root):
    global TOKENIZER, CORE
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer
    TOKENIZER = AutoTokenizer.from_pretrained(tokenizer_root, local_files_only=True,
                                             trust_remote_code=False)
    if not TOKENIZER.is_fast:
        raise ValueError("FAST_OFFSET_TOKENIZER_REQUIRED")
    path = Path(__file__).resolve().parents[2] / "src/tflt/loopscope/phase14_data.py"
    spec = importlib.util.spec_from_file_location("phase14_format_core", path)
    CORE = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(CORE)


def map_segments(labels, offsets, prompt_end, answer_end, content_end, eos_index):
    """Cross-boundary/empty offsets stay 0 (unmapped), never shift supervision."""
    result = [0] * len(labels)
    for index, (label, offset) in enumerate(zip(labels, offsets)):
        if label == -100:
            continue
        if index == eos_index:
            result[index] = 3
            continue
        start, end = offset
        if end <= start:
            continue
        if prompt_end <= start < end <= answer_end:
            result[index] = 1
        elif answer_end <= start < end <= content_end:
            result[index] = 2
    return result


def format_counts(answer, reference, content):
    final_line = content.splitlines()[-1].strip() if content.splitlines() else ""
    if re.fullmatch(r"Final answer: [A-D]", final_line):
        category = "strict_ad"
    elif MARKER.search(final_line):
        category = "other_text"
    else:
        category = "missing_marker"
    markers = len(MARKER.findall(answer))
    return {"samples": 1, "reference_multiline": int(len(reference.splitlines()) > 1),
            "original_answer_with_marker": int(markers > 0),
            "original_answer_marker_count": markers, "last_line_" + category: 1}


def process(rows):
    outputs = []
    try:
        for row in rows:
            messages = CORE.render_messages(row)
            prefix = TOKENIZER.apply_chat_template(messages[:1], tokenize=False,
                                                   add_generation_prompt=True)
            rendered = TOKENIZER.apply_chat_template(messages, tokenize=False,
                                                     add_generation_prompt=False)
            content = messages[1]["content"]
            if not rendered.startswith(prefix + content + TOKENIZER.eos_token):
                raise ValueError("RENDER_BOUNDARY_MISMATCH")
            encoded = TOKENIZER(rendered, add_special_tokens=False, return_offsets_mapping=True)
            counts = Counter(format_counts(row["answer"], row["reference_answer"], content))
            # Diagnostic tokenization may never replace the accepted input/mask.
            if encoded["input_ids"] == row["input_ids"]:
                segments = map_segments(row["labels"], encoded["offset_mapping"], len(prefix),
                    len(prefix) + len(row["answer"]), len(prefix) + len(content), row["supervised_end"] - 1)
            else:
                segments = [0] * len(row["labels"])
                counts["token_mapping_mismatch_samples"] += 1
            supervised = [segment for label, segment in zip(row["labels"], segments) if label != -100]
            sc = Counter(supervised)
            counts.update({"supervised_tokens": len(supervised), "original_tokens": sc[1],
                           "appended_tokens": sc[2], "eos_tokens": sc[3], "unmapped_tokens": sc[0],
                           "samples_with_unmapped": int(sc[0] > 0)})
            outputs.append((row["id"], segments, dict(counts)))
    except Exception:
        # Suppress third-party tokenizer exceptions that can include input text.
        raise RuntimeError("FORMAT_BATCH_FAILED") from None
    return outputs


def write_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)


def ordered_results(batches, tokenizer_root, workers):
    if workers == 1:
        initialize(tokenizer_root)
        for batch in batches:
            yield process(batch.to_pylist())
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize, initargs=(tokenizer_root,)) as pool:
        iterator, pending = iter(batches), deque()
        for _ in range(workers):
            batch = next(iterator, None)
            if batch is not None:
                pending.append(pool.submit(process, batch.to_pylist()))
        while pending:
            result = pending.popleft().result()
            batch = next(iterator, None)
            if batch is not None:
                pending.append(pool.submit(process, batch.to_pylist()))
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer-root", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if sys.platform == "darwin":
        raise ValueError("CLOUD_CPU_EXECUTION_REQUIRED")
    if not 1 <= args.workers <= 24:
        raise ValueError("WORKER_LIMIT")
    root, output = args.data_root, args.output
    if root.resolve() == output.resolve() or root.resolve() in output.resolve().parents:
        raise ValueError("ACCEPTED_DATA_READ_ONLY")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    manifest = json.loads((root / "source_manifest.json").read_text())
    if (manifest["revision"] != "8df5586005374acba25aecc4f5469ce30fec605c" or
            manifest["tokenizer_revision"] != "cdbee75f17c01a7cc42f958dc650907174af0554"):
        raise ValueError("SOURCE_IDENTITY_MISMATCH")
    train = json.loads((root / "train_ids.json").read_text())
    dev = json.loads((root / "dev_ids.json").read_text())
    calibration = json.loads((root / "calibration128_ids.json").read_text())
    metadata = {}
    with (root / "eligible_metadata.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            metadata[row["id"]] = row
    prefix, tokens, total = [], 0, 0
    for identity in train:
        prefix.append(identity)
        tokens += metadata[identity]["supervised_tokens"]
        total += metadata[identity]["total_tokens"]
        if tokens >= 1_000_000:
            break
    if tokens < 1_000_000 or calibration != train[:128]:
        raise ValueError("FROZEN_MEMBERSHIP_MISMATCH")
    write_json(output / "prefix1m_ids.json", prefix)
    updates = math.ceil(len(prefix) / 32)
    write_json(output / "prefix1m_summary.json", {"samples": len(prefix), "supervised_tokens": tokens,
        "total_tokens": total, "overshoot": tokens - 1_000_000,
        "last_sample_supervised_tokens": metadata[prefix[-1]]["supervised_tokens"],
        "optimizer_updates": updates, "warmup_updates": max(1, math.ceil(0.03 * updates)),
        "effective_batch": 32, "seed": 1401, "independent_short_schedule": True})
    groups = {"full_eligible": Counter(), "train": Counter(), "dev": Counter()}
    train_set, dev_set, seen = set(train), set(dev), set()
    import pyarrow.parquet as pq
    batches = pq.ParquetFile(root / "eligible.parquet").iter_batches(batch_size=128)
    with (output / "segments.jsonl").open("x") as stream:
        for result in ordered_results(batches, str(args.tokenizer_root or root / "tokenizer"), args.workers):
            for identity, segments, counts in result:
                if identity in seen:
                    raise ValueError("DUPLICATE_ACCEPTED_IDENTITY")
                seen.add(identity)
                groups["full_eligible"].update(counts)
                if identity in train_set:
                    groups["train"].update(counts)
                if identity in dev_set:
                    groups["dev"].update(counts)
                stream.write(json.dumps({"id": identity, "segment_ids": segments}) + "\n")
            if len(seen) % 4096 == 0:
                print(json.dumps({"stage": "format", "completed_rows": len(seen)}), flush=True)
    if seen != set(metadata) or groups["train"]["samples"] != len(train) or groups["dev"]["samples"] != len(dev):
        raise ValueError("FORMAT_COVERAGE_MISMATCH")
    for counts in groups.values():
        n = counts["samples"]
        counts["reference_multiline_rate"] = counts["reference_multiline"] / n
        counts["original_answer_with_marker_rate"] = counts["original_answer_with_marker"] / n
        counts["appended_supervised_token_fraction"] = counts["appended_tokens"] / counts["supervised_tokens"]
    summary = {"groups": groups, "elapsed_seconds": time.monotonic() - started,
        "source": manifest["repo"], "revision": manifest["revision"],
        "marker_definition": "case-insensitive literal Final answer followed by optional whitespace and colon",
        "last_line_definition": "last line of assistant content before template EOS; exact Final answer: [A-D]",
        "segment_ids": {"0": "unmapped or unsupervised", "1": "original answer", "2": "appended separator and final answer", "3": "EOS"},
        "mapping": "full-render offsets checked against accepted token IDs; crossing-boundary tokens unmapped",
        "accepted_data_modified": False, "complete": True}
    write_json(output / "format_summary.json", summary)
    print(json.dumps({"stage": "format_complete", "samples": len(seen), "prefix_samples": len(prefix)}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"stage": "format_failed", "error_type": type(exc).__name__}), flush=True)
        sys.exit(1)
