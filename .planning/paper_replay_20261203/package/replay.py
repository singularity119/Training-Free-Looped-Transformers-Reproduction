"""Force archived IDs through the registered [13,17) Qwen3.5-4B operators."""
import argparse
import copy
import io
import json
import os
import shutil
import sys
import tempfile
import time
import uuid
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
FROZEN = Path(os.environ.get("REPLAY_FROZEN", HERE / "frozen"))
sys.path[:0] = [str(FROZEN), str(FROZEN / "src")]

import numpy as np
import torch
from evaluation_setup import setup
from sfa_runtime import SFARuntime
from tflt.loopscope.phase11_adapter import generation_token_metadata, generation_forward_context
from tflt.loopscope.phase13_2.adapter import resolve_text_modules
from tflt.loopscope.phase13_2.probe import _reset_native_state, locate_answer
from tflt.loopscope.phase13_2.spectral import SpectralWindowAdapter

ARMS = (("native", "native"), ("k2", "k2"), ("sfa", "sfa"),
        ("k2", "sfa"), ("sfa", "k2"))
SCHEMA = 1


def divergence(k2, sfa):
    for index, (left, right) in enumerate(zip(k2, sfa)):
        if left != right:
            return {"status": "token_difference", "token_index": index,
                    "k2_token_id": left, "sfa_token_id": right}
    return {"status": "identical" if len(k2) == len(sfa) else "strict_prefix",
            "token_index": None, "k2_length": len(k2), "sfa_length": len(sfa)}


def event_plan(anchor, fork, history):
    plan = defaultdict(list)
    plan[0].append("P0")
    missing = {}
    if history != "native" and fork["token_index"] is not None:
        plan[fork["token_index"]].append("fork")
    else:
        missing["fork"] = "native_history" if history == "native" else fork["status"]
    for offset in (8, 4, 1, 0):
        label = f"Pans-{offset}" if offset else "Pans"
        if anchor["status"] != "ok":
            missing[label] = anchor["status"]
        elif anchor["token_index"] < offset:
            missing[label] = "before_prefill_prediction"
        else:
            plan[anchor["token_index"] - offset].append(label)
    return dict(plan), missing


def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def continuation_ids(tok, prefix, before, surface, original=None):
    """Keep every forced prefix ID. The original encoding wins for its surface."""
    if original is not None:
        ids = list(original)
    else:
        contextual = list(tok.encode(before + surface, add_special_tokens=False))
        ids = (contextual[len(prefix):] if contextual[:len(prefix)] == prefix else
               list(tok.encode(surface, add_special_tokens=False)))
    if not ids or decode(tok, prefix + ids) != before + surface:
        raise ValueError("candidate text cannot be realized after the fixed archived token prefix")
    return ids


def candidate_format(tok, generated, anchor, labels):
    if anchor["status"] != "ok":
        return {"mode": "bare_letters_without_answer_anchor",
                "short": {v: v for v in labels}, "full": {v: v for v in labels}}
    index = anchor["token_index"]
    before, through = decode(tok, generated[:index]), decode(tok, generated[:index + 1])
    logical = list(generated)
    if logical and logical[-1] == tok.eos_token_id:
        logical.pop()
    tail = decode(tok, logical)
    pos, value = anchor["character_start"], anchor["value"]
    if not (through.startswith(before) and tail.startswith(through) and
            len(before) <= pos < len(through) and tail[pos] == value):
        raise ValueError("archived answer token/character boundary drift")
    start = tail[len(before):pos]
    return {"mode": "source_answer_format",
            "short": {v: start + v + through[pos + 1:] for v in labels},
            "full": {v: start + v + tail[pos + 1:] for v in labels},
            "original_short": [generated[index]], "original_full": logical[index:],
            "original_value": value, "answer_index": index}


class Trace:
    """Use read-only layer hooks around the unchanged registered window adapter."""

    def __init__(self):
        self.key = None
        self.position = None
        self.entries = 0
        self.exits = 0
        self.arrays = {}
        self.names = {}

    def select(self, j, position):
        self.key = f"e{j}"
        self.position = position
        self.entries = self.exits = 0
        self.names = {}

    def put(self, name, tensor):
        if self.key is None:
            return
        key = self.key + "_" + name
        if key in self.arrays:
            raise RuntimeError(f"duplicate observed vector {key}")
        vector = tensor[0, self.position].detach().to(dtype=torch.float32, device="cpu").numpy().copy()
        if vector.ndim != 1 or not np.isfinite(vector).all():
            raise ValueError(f"invalid residual row {name}")
        self.arrays[key] = vector
        self.names[name] = key

    @contextmanager
    def install(self, model, adapter):
        _, layers, _, _ = resolve_text_modules(model)

        def enter(module, args, kwargs):
            if self.key is None:
                return
            state = args[0] if args else kwargs["hidden_states"]
            self.entries += 1
            if self.entries == 1:
                self.put("entry", state)
            elif self.entries == 2:
                self.put("after_t0", state)
            elif self.entries == 3:
                # Native stash reuses x0. It is never a third Euler step.
                observed = state[0, self.position].detach().float().cpu().numpy()
                if not np.array_equal(observed, self.arrays[self.names["entry"]]):
                    raise RuntimeError("cache commit did not start from the window entry")
            else:
                raise RuntimeError("unexpected extra window traversal")

        def first_exit(module, args, output):
            if self.key is not None:
                self.exits += 1
                if self.exits == 1:
                    self.put("native_exit", output)

        def last_exit(module, args, output):
            if self.key is not None and not adapter.replaying:
                self.put("after_t1", output)

        with ExitStack() as stack:
            stack.callback(layers[13].register_forward_pre_hook(enter, with_kwargs=True).remove)
            stack.callback(layers[16].register_forward_hook(first_exit).remove)
            if adapter is not None:
                stack.enter_context(adapter)
                stack.callback(layers[16].register_forward_hook(last_exit).remove)
            yield


class ObservedSFA(SFARuntime):
    def __init__(self, benchmark, trace):
        super().__init__("current_t", 2, 1.0, 2, benchmark)
        self.trace = trace

    def __call__(self, delta, t):
        self.trace.put(f"residual_before_t{t}", delta)
        edited = super().__call__(delta, t)
        self.trace.put(f"residual_after_t{t}", edited)
        return edited


def branch_score(original_forward, model, runtime, cache, mask, first_logp, ids):
    """A candidate gets a private hybrid cache and immutable prompt directions."""
    total = float(first_logp[ids[0]])
    if len(ids) == 1:
        return total
    branch = copy.deepcopy(cache)
    n = int(cache.get_seq_length())
    backbone = model.model
    rope = getattr(backbone, "rope_deltas", None)
    saved_rope = rope.clone() if torch.is_tensor(rope) else rope
    if runtime is not None:
        calls, summaries = len(runtime.calls), len(runtime.context_summaries)
        forwards = runtime._active["forward_count"]
    try:
        for previous, following in zip(ids, ids[1:]):
            mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
            with runtime.forward_context("decode", 1) if runtime else nullcontext():
                out = original_forward(input_ids=mask.new_tensor([[previous]]),
                    attention_mask=mask, past_key_values=branch, use_cache=True, logits_to_keep=1)
            branch = out.past_key_values
            if int(branch.get_seq_length()) != mask.shape[1]:
                raise RuntimeError("candidate cache length drift")
            total += float(out.logits[0, -1].float().log_softmax(-1)[following])
    finally:
        if hasattr(backbone, "rope_deltas"):
            backbone.rope_deltas = saved_rope
        if runtime is not None:
            del runtime.calls[calls:]
            del runtime.context_summaries[summaries:]
            runtime._active["forward_count"] = forwards
    if int(cache.get_seq_length()) != n:
        raise RuntimeError("candidate branch changed historical cache length")
    return total


def option_scores(tok, fmt, prefix, j, logits, logp, gold, scorer):
    before = decode(tok, prefix)
    def candidates(kind):
        result = {}
        for v, surface in fmt[kind].items():
            original = (fmt["original_" + kind] if j == fmt.get("answer_index") and
                        v == fmt.get("original_value") else None)
            result[v] = continuation_ids(tok, prefix, before, surface, original)
        return result
    fragments = candidates("short")
    one = all(len(ids) == 1 for ids in fragments.values())
    kind = "short" if one else "full"
    ids = fragments if one else candidates(kind)
    if len({tuple(seq) for seq in ids.values()}) != len(ids):
        raise ValueError("distinct options have identical encoded continuations")
    scores = {v: (float(logp[seq[0]]) if one else scorer(seq)) for v, seq in ids.items()}
    if not np.isfinite(list(scores.values())).all():
        raise ValueError("nonfinite option score")
    return {"method": "single_token_logprob" if one else "continuation_logprob",
            "candidate_prefix_mode": fmt["mode"], "scores": scores,
            "surfaces": fmt[kind], "token_ids": ids,
            "first_token_logits": {v: float(logits[seq[0]]) for v, seq in ids.items()},
            "margin": scores[gold] - max(x for v, x in scores.items() if v != gold)}


def analyze_replay(model, tok, row, arm, history, device="cuda"):
    started = time.monotonic()
    prompt, sources = row["input_ids"], row["sources"]
    source = sources[history]
    generated = source["generated_ids"]
    labels = list(row["choice_labels"])
    if not generated or len(labels) < 2 or row["gold"] not in labels:
        raise ValueError("missing archived generation or candidate identity")
    anchor = asdict(locate_answer(tok, generated, allowed_letters="".join(labels),
                                  truncated=source["truncated"], terminal_token_ids=[tok.eos_token_id]))
    if any(source["anchor"].get(k) != v for k, v in anchor.items()):
        raise ValueError(f"replay tokenizer/locator disagrees with archived alignment for {history}")
    fork = divergence(sources["k2"]["generated_ids"], sources["sfa"]["generated_ids"])
    archived = row["first_divergence"]
    expected = {"token_difference": "diverged", "identical": "identical", "strict_prefix": "prefix_only"}
    if (archived["token_index"], archived["status"]) != (fork["token_index"], expected[fork["status"]]):
        raise ValueError("archived first token divergence disagrees with the source IDs")
    plan, missing = event_plan(anchor, fork, history)
    fmt = candidate_format(tok, generated, anchor, labels)
    meta = generation_token_metadata(prompt, special_ids=tok.all_special_ids, pad_token_id=tok.pad_token_id)
    trace = Trace()
    runtime = ObservedSFA(row["benchmark"], trace) if arm == "sfa" else None
    adapter = (None if arm == "native" else SpectralWindowAdapter(model, 13,
        {"policy": "current_t" if runtime else "loop", "k": 2}, runtime))
    ids = torch.tensor([prompt], device=device, dtype=torch.long)
    full_mask = ids.new_ones((1, len(prompt) + len(generated)))
    forced = ids.new_tensor(generated)
    original = model.forward
    context = generation_forward_context(model, runtime, row["identity"], prompt,
        special_ids=tok.all_special_ids, pad_token_id=tok.pad_token_id)
    cache = None
    events = []
    _reset_native_state(model)
    try:
        with torch.inference_mode(), context as lifecycle, trace.install(model, adapter):
            for j, next_id in enumerate(generated):
                length = len(prompt) + j
                target = meta["position"] if j == 0 else 0
                if j in plan:
                    trace.select(j, target)
                mask = full_mask[:, :length]
                out = model(input_ids=ids if j == 0 else forced[j - 1:j].view(1, 1),
                    past_key_values=cache, attention_mask=mask, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                if j not in plan:
                    continue
                trace.key = None
                passes = 1 if adapter is None else 3
                if (trace.entries, trace.exits) != (passes, passes):
                    raise RuntimeError("window traversal count drift")
                if adapter and adapter.last_counts != {"virtual_passes": 2, "stash_passes": 1}:
                    raise RuntimeError("registered window lifecycle drift")
                logits = out.logits[0, -1].detach().float()
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError("nonfinite sampled logits")
                logp = logits.log_softmax(-1)
                options = option_scores(tok, fmt, prompt + generated[:j], j, logits, logp,
                    row["gold"], lambda sequence: branch_score(original, model, runtime,
                                                               cache, mask, logp, sequence))
                item = {"consumed": j, "prediction_position": length - 1,
                        "target_position": target if j == 0 else length - 1,
                        "target_token_id": prompt[target] if j == 0 else generated[j - 1],
                        "prediction_input_token_id": prompt[-1] if j == 0 else generated[j - 1],
                        "labels": plan[j], "vectors": dict(trace.names),
                        "virtual_updates": 0 if adapter is None else 2,
                        "extra_cache_stash_traversals": 0 if adapter is None else 1,
                        "forced_next_id": next_id, "forced_next_logprob": float(logp[next_id]),
                        "argmax_id": int(logits.argmax()), "options": options, "options_reason": None}
                if "fork" in plan[j]:
                    item["fork_logprobs"] = {s: float(logp[fork[s + "_token_id"]]) for s in ("k2", "sfa")}
                events.append(item)
        if lifecycle["prefill_count"] != 1 or lifecycle["decode_count"] != len(generated) - 1:
            raise RuntimeError("incomplete teacher-forced archived token replay")
        summary = runtime.compact_summary() if runtime else None
        if summary and (summary["fit_count"], summary["decode_refits"], summary["bank_released"],
                        summary["non_target_max_change"]) != (2, 0, True, 0):
            raise RuntimeError("invalid SFA fit, target or release schedule")
    finally:
        _reset_native_state(model)
    record = {"schema_version": SCHEMA, "identity": row["identity"], "benchmark": row["benchmark"],
              "panel_index": row["panel_index"], "arm": arm, "history": history,
              "gold": row["gold"], "choice_labels": labels, "historical_status": source["outcome"],
              "anchor": anchor, "fork": fork, "missing_events": missing, "events": events,
              "input_ids": prompt, "generated_ids": generated, "truncated": source["truncated"],
              "prefill_count": 1, "decode_count": len(generated) - 1, "sfa": summary,
              "seconds": time.monotonic() - started}
    return record, trace.arrays


def read_vectors(path):
    # Jindo only needs a sequential read. ZIP navigation stays in local memory.
    buffer = io.BytesIO(path.read_bytes())
    if not zipfile.is_zipfile(buffer):
        raise zipfile.BadZipFile(f"incomplete NPZ: {path}")
    buffer.seek(0)
    return np.load(buffer, allow_pickle=False)


def validate(path, row, arm, history):
    rec = json.loads(path.read_bytes())
    source = row["sources"][history]
    expected = {"schema_version": SCHEMA, "panel_index": row["panel_index"], "identity": row["identity"],
                "benchmark": row["benchmark"], "arm": arm, "history": history, "gold": row["gold"],
                "choice_labels": list(row["choice_labels"]), "historical_status": source["outcome"],
                "input_ids": row["input_ids"], "generated_ids": source["generated_ids"],
                "truncated": source["truncated"], "prefill_count": 1,
                "decode_count": len(source["generated_ids"]) - 1}
    if any(rec[k] != v for k, v in expected.items()):
        raise ValueError(f"saved record differs from panel or receipt {path}")
    if any(source["anchor"].get(k) != v for k, v in rec["anchor"].items()):
        raise ValueError("saved answer alignment drift")
    current_fork = divergence(row["sources"]["k2"]["generated_ids"], row["sources"]["sfa"]["generated_ids"])
    plan, missing = event_plan(rec["anchor"], current_fork, history)
    if rec["fork"] != current_fork or rec["missing_events"] != missing or [
            (e["consumed"], e["labels"]) for e in rec["events"]] != sorted(plan.items()):
        raise ValueError("saved event alignment drift")
    expected_names = {"entry", "native_exit"}
    if arm != "native":
        expected_names.update(("after_t0", "after_t1"))
    if arm == "sfa":
        expected_names.update(f"residual_{side}_t{t}" for side in ("before", "after") for t in (0, 1))
    with read_vectors(path.with_suffix(".npz")) as arrays:
        if len(arrays.files) != len(rec["events"]) * len(expected_names):
            raise ValueError("vector archive size drift")
        for event in rec["events"]:
            if set(event["vectors"]) != expected_names:
                raise ValueError("missing event vectors")
            options = event["options"]
            labels = set(expected["choice_labels"])
            if (set(options["scores"]) != labels or set(options["token_ids"]) != labels or
                    set(options["surfaces"]) != labels or
                    options["method"] not in ("single_token_logprob", "continuation_logprob") or
                    not all(np.isfinite(v) for v in options["scores"].values()) or
                    not all(options["token_ids"].values()) or
                    event["prediction_position"] != len(rec["input_ids"]) + event["consumed"] - 1):
                raise ValueError("invalid stored event position or candidate comparison")
            scores = options["scores"]
            if options["margin"] != scores[row["gold"]] - max(scores[k] for k in labels - {row["gold"]}):
                raise ValueError("incorrect stored answer margin")
            for name, key in event["vectors"].items():
                v = arrays[key]
                if key != f"e{event['consumed']}_{name}" or v.shape != (2560,) or not np.isfinite(v).all():
                    raise ValueError(f"invalid stored Qwen3.5-4B vector {key}")
    return rec


def check_shared_prefixes(directory, row):
    """Compare separately executed paths before revealing either first different ID."""
    evidence = []
    for arm in ("k2", "sfa"):
        paths = [directory / f"{arm}__{history}.json" for history in ("k2", "sfa")]
        records = [json.loads(p.read_bytes()) for p in paths]
        fork = records[0]["fork"]["token_index"]
        left, right = (r["generated_ids"] for r in records)
        limit = fork if fork is not None else min(len(left), len(right)) - 1
        if left[:limit] != right[:limit]:
            raise ValueError("claimed shared prefix differs in original tokens")
        by_position = [{e["consumed"]: e for e in r["events"]} for r in records]
        common = sorted(j for j in set(by_position[0]) & set(by_position[1]) if j <= limit)
        if 0 not in common or (fork is not None and fork not in common):
            raise ValueError("shared-prefix P0 or first-difference forward is missing")
        with read_vectors(paths[0].with_suffix(".npz")) as a, read_vectors(paths[1].with_suffix(".npz")) as b:
            for j in common:
                ea, eb = [events[j] for events in by_position]
                if ea["target_position"] != eb["target_position"]:
                    raise ValueError("different intervention positions on identical prefixes")
                max_abs = 0.
                for name, key in ea["vectors"].items():
                    va, vb = a[key], b[eb["vectors"][name]]
                    np.testing.assert_allclose(va, vb, atol=0.02, rtol=0.02)
                    max_abs = max(max_abs, float(np.max(np.abs(va - vb))))
                fork_abs = None
                if j == fork:
                    la, lb = ([e["fork_logprobs"][s] for s in ("k2", "sfa")] for e in (ea, eb))
                    np.testing.assert_allclose(la, lb, atol=0.02, rtol=0.02)
                    fork_abs = float(np.max(np.abs(np.subtract(la, lb))))
                evidence.append({"arm": arm, "consumed": j, "is_fork": j == fork,
                                 "vector_max_abs": max_abs, "fork_logprob_max_abs": fork_abs})
    return {"panel_index": row["panel_index"], "identity": row["identity"],
            "paths": len(ARMS), "shared_prefix_checks": evidence, "atol": 0.02, "rtol": 0.02}


def publish_file(local, destination):
    """Only sequential operations touch the mounted object, including the readback."""
    block = 256 * 1024
    with local.open("rb") as source, destination.open("wb") as target:
        shutil.copyfileobj(source, target, length=block)
    with local.open("rb") as source, destination.open("rb") as target:
        for expected in iter(lambda: source.read(block), b""):
            if target.read(len(expected)) != expected:
                raise IOError(f"published object differs from local file: {destination}")
        if target.read(1):
            raise IOError(f"unexpected trailing bytes: {destination}")


def stage_json(path, obj):
    encoded = json.dumps(obj, ensure_ascii=False, allow_nan=False)
    path.write_text(encoded, encoding="utf-8")
    if json.loads(path.read_bytes()) != json.loads(encoded):
        raise ValueError(f"local JSON differs after serialization: {path}")


def publish_json(path, obj):
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="replay_json_") as tmp:
        local = Path(tmp) / path.name
        stage_json(local, obj)
        publish_file(local, path)


def check_output_mount(run):
    """Exercise the real object's write, close and readback before model loading."""
    vector = np.array([0., 1., -2.], dtype=np.float32)
    dest = run / "writer_probe.npz"
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="replay_writer_") as tmp:
        local = Path(tmp) / dest.name
        np.savez_compressed(local, test_row=vector)
        with read_vectors(local) as archive:
            np.testing.assert_array_equal(archive["test_row"], vector)
        publish_file(local, dest)
        with read_vectors(dest) as archive:
            np.testing.assert_array_equal(archive["test_row"], vector)
    publish_json(run / "writer_probe.json", {"archive": dest.name, "sequential_readback": True})


def completed_record(path, row, arm, history):
    try:
        validate(path, row, arm, history)
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError, zipfile.BadZipFile, EOFError):
        return False
    return True


def publish_record(path, row, arm, history, rec, arrays):
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="replay_pair_") as tmp:
        local = Path(tmp) / path.name
        stage_json(local, rec)
        archive = local.with_suffix(".npz")
        np.savez_compressed(archive, **arrays)
        validate(local, row, arm, history)
        # Only a previously incomplete pair can reach this point. Remove its
        # old marker before replacing the NPZ. The final JSON commits the pair.
        if path.exists():
            path.unlink()
        publish_file(archive, path.with_suffix(".npz"))
        publish_file(local, path)


def load_model(checkpoint, run):
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="replay_setup_") as tmp:
        local = Path(tmp)
        try:
            return setup(SimpleNamespace(checkpoint=checkpoint,
                worker_index=0, worker_count=1, gpu_model="A100", kernel_policy="native",
                attention_backend="sdpa", output_dir=local))
        finally:
            # Preserve any startup diagnostics returned before an error too.
            for item in sorted(local.glob("*.json")):
                json.loads(item.read_bytes())
                publish_file(item, run / item.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.panel.open() if line.strip()]
    if not 0 < len(rows) <= 128 or len({r["panel_index"] for r in rows}) != len(rows) or len({
            (r["benchmark"], r["identity"]) for r in rows}) != len(rows):
        raise ValueError("invalid panel coverage")
    canaries = Counter(r["benchmark"] for r in rows if r["canary"])
    if set(canaries) != {r["benchmark"] for r in rows} or max(canaries.values()) > 8:
        raise ValueError("missing or oversized per-benchmark canary")
    run = args.output_dir / "attempts" / uuid.uuid4().hex
    run.mkdir(parents=True)
    check_output_mount(run)
    model = None
    for stage in ("canary", "remaining"):
        subset = [r for r in rows if r["canary"] == (stage == "canary")]
        for row in subset:
            directory = args.output_dir / "records" / f"{row['panel_index']:03d}"
            directory.mkdir(parents=True, exist_ok=True)
            for arm, history in ARMS:
                path = directory / f"{arm}__{history}.json"
                if not completed_record(path, row, arm, history):
                    if model is None:
                        torch.manual_seed(20261104)
                        model, tok, _, _, _ = load_model(args.checkpoint, run)
                    rec, arrays = analyze_replay(model, tok, row, arm, history)
                    publish_record(path, row, arm, history, rec, arrays)
                    validate(path, row, arm, history)
                print(json.dumps({"stage": stage, "panel_index": row["panel_index"], "arm": arm,
                                  "history": history, "verified": True}), flush=True)
            publish_json(directory / "verified.json", check_shared_prefixes(directory, row))
        publish_json(args.output_dir / (stage + ".json"), {"verified_rows": len(subset),
            "records": len(subset) * len(ARMS), "panel_indices": [r["panel_index"] for r in subset]})
    publish_json(args.output_dir / "complete.json", {"questions": len(rows), "paths": len(rows) * len(ARMS)})


if __name__ == "__main__":
    main()
