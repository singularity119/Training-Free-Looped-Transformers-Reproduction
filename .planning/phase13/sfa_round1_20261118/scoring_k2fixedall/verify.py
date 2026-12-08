"""Verify sealed local Phase 13 SFA raw generation records; never load target gold."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import random


ROUND = Path('/Users/singularity/Desktop/tflt_digai/tflt/.planning/phase13/sfa_round1_20261118/nebula/attempts/k2fixedall_20261119165006/mount_package')
TOKENIZER = Path('/Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_b_20261026T1040Z/tokenizer/tokenizer.json')
PANELS = (("GPQA", "gpqa_main", 448), ("MMLU-Pro", "mmlupro", 1203),
          ("LogiQA", "logiqa2", 256), ("BBH", "bbh", 256))
EOS = {151643, 151645}
GROUPS = {f"sfa_{policy}_m{m}_l{strength:.1f}": (policy, m, strength)
          for policy in ("fixed_t0_all",) for m in (1, 2)
          for strength in (0.1, 0.5, 0.9, 1.0)}
SMOKE = {"sfa_fixed_t0_m1_l0.1", "sfa_current_t_m2_l1.0"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def match(actual, expected, section):
    for key, value in expected.items():
        check(key in actual and actual[key] == value, f"{section}.{key} differs")


def finite_time(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


@lru_cache(maxsize=2163)
def expected_seed(bench, identity):
    frame = bytearray((20261118).to_bytes(4, "big"))
    for name in (bench, identity):
        data = name.encode("utf-8")
        frame.extend(len(data).to_bytes(4, "big"))
        frame.extend(data)
    return random.Random(int.from_bytes(frame, "big")).getrandbits(63)


def load_inputs(mode, tok, tokenizer_path):
    config = json.loads(tokenizer_path.with_name("tokenizer_config.json").read_text())
    special = set(config["additional_special_tokens"]) | {config["eos_token"], config["pad_token"]}
    excluded = {tok.token_to_id(token) for token in special}
    check(None not in excluded, "tokenizer missing a declared special token")
    inputs, expected = {}, {}
    for bench, stem, size in PANELS:
        with (ROUND / "inputs" / (stem + ".jsonl")).open(encoding="utf8") as stream:
            rows = [json.loads(line) for line in stream]
        check(len(rows) == len({r["identity"] for r in rows}) == size, f"{bench} input count")
        for i, r in enumerate(rows):
            match(r, dict(bench=bench, bench_index=i), "input")
        if mode == "smoke":
            rows = [max(rows, key=lambda r: len(r["input_ids"]))]
        for row in rows:
            key = bench, row["identity"]
            ids = row["input_ids"]
            check(tok.encode(row["prompt"], add_special_tokens=False).ids == ids,
                  f"frozen prompt tokenization changed: {key}")
            positions = [i for i, token in enumerate(ids) if token not in excluded]
            inputs[key] = row, len(positions), positions[-1]
            for group in GROUPS:
                if mode == "formal" or group in SMOKE:
                    expected[(*key, group)] = len(expected)
    return inputs, expected


def check_generation(raw, tok, limit):
    ids = raw["generated_token_ids"]
    check(isinstance(ids, list) and 0 < len(ids) <= limit, "generated length")
    check(all(type(i) is int and 0 <= i < 151936 for i in ids), "invalid Qwen output token ID")
    ended = ids[-1] in EOS
    check(not EOS.intersection(ids[:-1]) and (ended or len(ids) == limit), "EOS/budget mismatch")
    match(raw, dict(generated_token_count=len(ids), max_new_tokens=limit, last_token_id=ids[-1],
                    eos_reached=ended, end_reason="eos" if ended else "length_limit",
                    truncated=not ended, eos_token_ids=sorted(EOS)), "generation")
    match(raw["effective_generation_config"],
          dict(do_sample=False, num_beams=1, use_cache=True, repetition_penalty=1.,
               max_new_tokens=limit, eos_token_id=[151645, 151643], pad_token_id=151643),
          "effective_generation_config")
    for field, skip in (("raw_completion", True), ("generated_text_with_special_tokens", False)):
        check(raw[field] == tok.decode(ids, skip_special_tokens=skip), field + " token decoding")
    return len(ids) - 1


def check_diagnostics(raw, reference, policy, m, strength, decodes):
    row, fit_rows, position = reference
    d = raw["diagnostics"]
    seed = expected_seed(row["bench"], row["identity"])
    current = policy == "current_t"
    fit_steps = (0, 1) if current else (0,)
    match(d, dict(direction_estimator="sfa_power", direction_policy=policy, k=2, m=m,
                  strength=strength, seed=seed, fit_count=len(fit_steps), decode_refits=0,
                  prefill_position=position, decode_positions=[0] if decodes else [],
                  non_target_max_change=0, fit_error_count=0, fit_errors=[], bank_released=True),
          "diagnostics")
    check(d["cache_reset_count"] >= 1, "no question-state reset")
    fits = d["fit_metadata_by_t"]
    check(set(fits) == {str(t) for t in fit_steps}, "fit timesteps")
    for fit in fits.values():
        match(fit, dict(direction_estimator="sfa_power", m=m, seed=seed, rows=fit_rows,
                        hidden_width=2560), "fit_metadata")
        check(fit["device"].split(":")[0] == "cuda", "fit device")
    for field, scope in (("direction_gpu_event_ms", "gpu_timing_scope"),
                         ("direction_wall_ms", "wall_timing_scope")):
        check(d[scope] and all(finite_time(f[field]) for f in fits.values()), f"{field} source")
        check(math.isclose(sum(f[field] for f in fits.values()), d[field], abs_tol=1e-5),
              f"{field} sum")
    for kind, count in (("prefill", 1), ("decode", decodes)):
        steps = d["calls_by_kind_and_t"][kind]
        check(len(steps) == 2, f"{kind} step count")
        for t, step in enumerate(steps):
            use = count if (policy == "fixed_t0_all" or current or t == 1) else 0
            match(step, dict(t=t, callbacks=count, fits=int(kind == "prefill" and t in fit_steps),
                             uses=use), f"{kind}[{t}]")
            changed = step["changed_target"]
            check(type(changed) is int and 0 <= changed <= use, f"{kind}[{t}].changed_target")
            # A real smoke must demonstrate visible writes at the intended call sites.
            if raw["mode"] == "smoke" and (policy == "fixed_t0_all" or current or t == 1):
                check(changed > 0, f"smoke did not exercise {kind}[{t}] intervention")
    evidence = raw["runtime_evidence"]
    match(evidence, dict(prefill_count=1, decode_count=decodes, cache_growth_closed=True,
                         last_cache_length=len(row["input_ids"]) + decodes,
                         window_zero_based_inclusive=[15, 18], boundaries=[15, 19],
                         cache_strategy="first", decode_mode="full", spectral_runtime_created=True,
                         direction_fitting_enabled=True,
                         calls_per_forward_per_layer=3), "runtime_evidence")
    check(evidence["original_layer_calls"] ==
          {str(i): {"prefill": 3, "decode": 3 * decodes} for i in range(15, 19)}, "layer calls")


def verify_record(raw, reference, recipe, mode, tok):
    policy, m, strength = recipe
    row = reference[0]
    match(raw, dict(mode=mode, status="OK", target_gold_loaded=False, model_seed=20261104,
                    schema="loopscope.phase13.sfa.v1"), "record")
    check(not {"gold", "answer", "target", "correct", "answer_index"}.intersection(raw),
          "unexpected target-bearing field")
    for field, value in row.items():
        key = "input_token_ids" if field == "input_ids" else field
        check(raw[key] == value, f"historical {key} differs")
    match(raw["config"], dict(k=2, policy=policy, m=m, strength=strength,
                              direction_estimator="sfa_power", group_id=raw["group_id"]), "config")
    check(finite_time(raw["elapsed_seconds"]) and raw["elapsed_seconds"] > 0, "elapsed_seconds")
    decodes = check_generation(raw, tok, 4 if mode == "smoke" else 8192)
    check_diagnostics(raw, reference, policy, m, strength, decodes)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path, help="local attempt output directories")
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="new verification directory")
    parser.add_argument("--tokenizer-json", type=Path, default=TOKENIZER)
    args = parser.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(args.tokenizer_json))
    inputs, expected = load_inputs(args.mode, tok, args.tokenizer_json)
    by_index = {i: key for key, i in expected.items()}
    valid, duplicates, invalid, failures = {}, [], [], []
    unexpected = []
    totals = defaultdict(Counter)
    for root in args.roots:
        check(root.is_dir(), f"missing root: {root}")
        for marker in sorted(root.rglob("*failure*.json")):
            failure = dict(path=str(marker.resolve()))
            try:
                payload = json.loads(marker.read_text(encoding="utf8"))
                failure.update({field: payload[field] for field in (
                    "work_index", "bench", "identity", "group_id", "exception", "reason", "completed")
                    if field in payload})
            except (OSError, ValueError, TypeError) as exc:
                failure["read_error"] = str(exc)
            failures.append(failure)
        for path in sorted(root.glob("worker-*/records/*.json")):
            key = None
            try:
                i = int(path.stem)
                check(i in by_index and path.stem == f"{i:06d}", "unexpected record filename")
                key = by_index[i]
                record = json.loads(path.read_text(encoding="utf8"))
                observed = record["bench"], record["identity"], record["group_id"]
                if observed not in expected or observed != key:
                    unexpected.append(dict(key=observed, expected_key=key, path=str(path.resolve())))
                    continue
                match(record, dict(work_index=i, rank=int(path.parents[1].name.removeprefix("worker-"))),
                      "worker assignment")
                verify_record(record, inputs[key[:2]], GROUPS[key[2]], args.mode, tok)
            except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
                invalid.append(dict(key=key, path=str(path.resolve()), reason=str(exc)))
                continue
            if key in valid:
                duplicates.append(dict(key=key, paths=[str(valid[key]), str(path.resolve())]))
                continue
            valid[key] = path.resolve()
            cell = totals[key[0], key[2]]
            cell["unique_valid"] += 1
            cell["elapsed_seconds"] += record["elapsed_seconds"]
            for name in ("fit_count", "decode_refits", "fit_error_count", "direction_gpu_event_ms",
                         "direction_wall_ms"):
                cell[name] += record["diagnostics"][name]
            for kind, steps in record["diagnostics"]["calls_by_kind_and_t"].items():
                for step in steps:
                    for metric in ("fits", "uses", "changed_target"):
                        cell[f"{kind}_t{step['t']}_{metric}"] += step[metric]

    missing = [key for key in expected if key not in valid]
    complete = not (missing or duplicates or unexpected or any(r["key"] is None for r in invalid))
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "missing_keys.json", missing)
    cells = Counter((key[0], key[2]) for key in expected)
    report = dict(mode=args.mode, complete=complete, expected=len(expected), unique_valid=len(valid),
                  missing_count=len(missing), duplicate_valid=duplicates, unexpected=unexpected,
                  invalid_attempt_records=invalid, failure_markers=failures, target_gold_loaded=False,
                  cells=[dict(bench=b, group_id=g, expected=n, **({"unique_valid": 0} | totals[b, g]))
                         for (b, g), n in cells.items()])
    write_json(output / "verification.json", report)
    if complete and args.mode == "formal":
        with (output / "canonical_index.jsonl").open("x", encoding="utf8") as stream:
            for key in expected:
                bench, identity, group = key
                policy, m, strength = GROUPS[group]
                index = dict(bench=bench, identity=identity, policy=policy, m=m,
                             raw_path=str(valid[key]), **{"lambda": strength})
                stream.write(json.dumps(index, ensure_ascii=False) + "\n")
    print(json.dumps(dict(complete=complete, expected=len(expected), valid=len(valid),
                          missing=len(missing), duplicate_valid=len(duplicates), unexpected=len(unexpected),
                          invalid=len(invalid), failure_markers=len(failures), output=str(output))))
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
