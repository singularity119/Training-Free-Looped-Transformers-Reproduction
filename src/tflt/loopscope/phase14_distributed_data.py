"""Cloud-only membership/row loader for Gate B 16-rank preflight.

Returned identities and token arrays are runtime inputs, never logging payloads.
Only ``summary`` is suitable for agent-visible aggregate evidence.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

WORLD_SIZE = 16
LR_SAMPLES = 8192


def rank_update_batches(train, rank, rank_batch_size=32, full_epoch=False):
    """Contiguous rank slices preserve the same complete LR prefix."""
    if rank_batch_size not in (16, 32) or not 0 <= rank < WORLD_SIZE:
        raise ValueError("UNSUPPORTED_RANK_BATCH")
    global_batch = WORLD_SIZE * rank_batch_size
    global_batches = [train[start:start + global_batch]
                      for start in range(0, len(train) if full_epoch else LR_SAMPLES, global_batch)]
    if not full_epoch and any(len(batch) != global_batch for batch in global_batches):
        raise ValueError("INCOMPLETE_GLOBAL_BATCH")
    batches = []
    for batch in global_batches:
        size, extra = divmod(len(batch), WORLD_SIZE)
        start = rank * size + min(rank, extra)
        batches.append(batch[start:start + size + (rank < extra)])
    return global_batches, batches


def _read_ids(path):
    values = json.loads(path.read_text())
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError("INVALID_MEMBERSHIP_LIST")
    if len(set(values)) != len(values):
        raise ValueError("DUPLICATE_MEMBERSHIP_IDENTITY")
    return values


def _counts(members, metadata):
    return {"samples": len(members),
            "supervised_tokens": sum(metadata[value]["supervised_tokens"] for value in members),
            "total_tokens": sum(metadata[value]["total_tokens"] for value in members)}


def load_distributed_rows(data_root, format_root, rank, world_size=16, rank_batch_size=32, full_epoch=False):
    """Return ``(rows, ids, summary)`` for one fixed 16-way data-parallel rank.

    Each train update owns the contiguous rank slice of its original global
    global256/512 block. Dev/calibration use rank strides, preserving complete
    global membership. Resource input is the same longest train row repeated
    rank_batch_size times on every rank. No source text columns are read.
    """
    if sys.platform == "darwin":
        raise ValueError("CLOUD_DATA_EXECUTION_REQUIRED")
    if world_size != WORLD_SIZE or not isinstance(rank, int) or isinstance(rank, bool) or not 0 <= rank < world_size:
        raise ValueError("EXACT_SIXTEEN_RANKS_REQUIRED")
    if rank_batch_size not in (16, 32):
        raise ValueError("UNSUPPORTED_RANK_BATCH")
    global_batch = world_size * rank_batch_size
    natural_samples = global_batch * 7
    root, format_root = Path(data_root), Path(format_root)
    train = _read_ids(root / "train_ids.json")
    dev = _read_ids(root / "dev_ids.json")
    calibration = _read_ids(root / "calibration128_ids.json")
    old_prefix = _read_ids(format_root / "prefix1m_ids.json")
    if len(train) != 124619 or len(dev) != 1500 or len(calibration) != 128:
        raise ValueError("FROZEN_DATA_COUNTS_MISMATCH")
    if calibration != train[:128] or set(train).intersection(dev):
        raise ValueError("FROZEN_SPLIT_CALIBRATION_MISMATCH")
    metadata = {}
    with (root / "eligible_metadata.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            identity = row["id"]
            if identity in metadata:
                raise ValueError("DUPLICATE_METADATA_IDENTITY")
            if not 0 < row["supervised_tokens"] <= row["total_tokens"]:
                raise ValueError("INVALID_METADATA_TOKEN_COUNTS")
            metadata[identity] = {key: row[key] for key in ("supervised_tokens", "total_tokens")}
    if not set(train + dev).issubset(metadata):
        raise ValueError("MISSING_MEMBERSHIP_METADATA")
    tokens, prefix_end = 0, 0
    for identity in train:
        tokens += metadata[identity]["supervised_tokens"]
        prefix_end += 1
        if tokens >= 1_000_000:
            break
    if tokens < 1_000_000 or old_prefix != train[:prefix_end]:
        raise ValueError("PREVIOUS_PREFIX_TRAIN_ORDER_MISMATCH")
    # Stable tie handling follows existing train order, never a data-dependent
    # secondary selection. Every rank independently derives the same row.
    longest = max(train, key=lambda identity: metadata[identity]["total_tokens"])
    if metadata[longest]["total_tokens"] != 4352:
        raise ValueError("FROZEN_LONGEST_TRAIN_LENGTH_MISMATCH")
    global_batches, batches = rank_update_batches(train, rank, rank_batch_size, full_epoch)
    if full_epoch and _counts(train, metadata) != {"samples": 124619, "supervised_tokens": 51704065, "total_tokens": 61776129}:
        raise ValueError("FULL_EPOCH_FROZEN_TOKEN_COUNTS_MISMATCH")
    natural_batches = batches[:7]
    flat = [identity for batch in batches for identity in batch]
    ids = {"train": flat, "lr": flat, "train_batches": batches, "lr_batches": batches,
           "natural": [identity for batch in natural_batches for identity in batch],
           "natural_batches": natural_batches, "dev": dev[rank::world_size],
           "calibration": calibration[rank::world_size], "resource": [longest] * rank_batch_size}
    wanted = set(flat + ids["dev"] + ids["calibration"] + [longest])
    columns = ["id", "input_ids", "labels", "attention_mask", "prompt_tokens",
               "supervised_tokens", "total_tokens"]
    import pyarrow.parquet as pq
    rows = {}
    for batch in pq.ParquetFile(root / "eligible.parquet").iter_batches(batch_size=128, columns=columns):
        for row in batch.to_pylist():
            identity = row["id"]
            if identity not in wanted:
                continue
            if identity in rows:
                raise ValueError("DUPLICATE_REQUIRED_DATA_IDENTITY")
            length = len(row["input_ids"])
            count = sum(value != -100 for value in row["labels"][1:])
            if (length != row["total_tokens"] or len(row["labels"]) != length
                    or len(row["attention_mask"]) != length
                    or count != row["supervised_tokens"]
                    or metadata[identity]["total_tokens"] != length
                    or metadata[identity]["supervised_tokens"] != count):
                raise ValueError("REQUIRED_ROW_TOKEN_COUNTS_MISMATCH")
            rows[identity] = row
    if set(rows) != wanted:
        raise ValueError("MISSING_REQUIRED_DATA_IDENTITIES")
    dev_wanted, seen_segments = set(ids["dev"]), set()
    with (format_root / "segments.jsonl").open() as stream:
        for line in stream:
            sidecar = json.loads(line)
            identity = sidecar["id"]
            if identity not in dev_wanted:
                continue
            segments = sidecar["segment_ids"]
            if identity in seen_segments:
                raise ValueError("DUPLICATE_DEV_SEGMENT_SIDECAR")
            if len(segments) != rows[identity]["total_tokens"] or any(value not in (0, 1, 2, 3) for value in segments):
                raise ValueError("INVALID_DEV_SEGMENT_SIDECAR")
            rows[identity]["segment_ids"] = segments
            seen_segments.add(identity)
    if seen_segments != dev_wanted:
        raise ValueError("MISSING_DEV_SEGMENT_SIDECAR")
    summary = {"rank": rank, "world_size": world_size, "microbatch": rank_batch_size,
        "global_batch": global_batch, "accumulation": 1, "lr_updates": len(batches),
        "natural_updates": 7, "natural_warmup_updates": 2, "natural_timed_updates": 5,
        "fixed_train_count": len(train), "previous_prefix_verified": True,
        "previous_prefix": _counts(old_prefix, metadata), "longest_train_tokens": 4352,
        "full_epoch": full_epoch,
        "global": {"lr": _counts(train if full_epoch else train[:LR_SAMPLES], metadata),
                   "natural": _counts(train[:natural_samples], metadata),
                   "dev": _counts(dev, metadata), "calibration": _counts(calibration, metadata),
                   "resource": _counts([longest] * global_batch, metadata)},
        "local": {key: _counts(ids[key], metadata) for key in ("lr", "natural", "dev", "calibration", "resource")},
        "global_updates": [_counts(batch, metadata) for batch in global_batches],
        "local_updates": [_counts(batch, metadata) for batch in batches],
        "loaded_unique_rows": len(rows), "dev_segment_sidecar_complete": True,
        "member_rule": f"original train order; contiguous rank{rank_batch_size} within each global{global_batch} block",
        "diagnostic_counts_only": True}
    return rows, ids, summary
