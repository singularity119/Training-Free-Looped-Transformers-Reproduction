"""CPU-only readback and coverage checks for Gate C calibration acquisition."""
from collections import Counter
import json
import math
from pathlib import Path


POLICIES = ("native", "fused")
MISSING_STATUSES = {"truncated", "no_final_commitment", "ambiguous_commitments",
                    "no_terminal_commitment", "unstable_token_boundary"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _token_ids(value, name):
    _require(isinstance(value, list) and bool(value), name + " must be nonempty")
    _require(all(type(x) is int and 0 <= x < 248320 for x in value),
             name + " contains invalid token IDs")


def _probe(value, position, name):
    _require(isinstance(value, dict), name + " must be present")
    _require(type(value.get("prediction_position")) is int
             and value["prediction_position"] == position, name + " position differs")
    for field in ("entropy", "kl_to_final"):
        values = value.get(field)
        _require(isinstance(values, list) and len(values) == 33,
                 name + "." + field + " must contain B0..B32")
        _require(all(type(x) in (int, float) and math.isfinite(x) for x in values),
                 name + "." + field + " must be finite")
    projection = value.get("projection_max_abs")
    _require(type(projection) in (int, float) and math.isfinite(projection)
             and projection >= 0, name + " projection error must be finite/nonnegative")
    # The producer's atol+rtol native-logit comparison is decisive; an absolute
    # max error alone cannot reproduce a relative-tolerance assertion.


def validate_record(record, expected_row, policy, attention_backend=None):
    """Return the record after validation; raise ValueError on invalid evidence.

    This checks serialization, identity and positions, not the GPU forward or
    tokenizer's rendering. It never reads labels or evaluates answer correctness.
    """
    _require(policy in POLICIES, "unknown kernel policy")
    _require(isinstance(record, dict), "record must be an object")
    _require(record.get("schema_version") == 1, "unsupported schema version")
    _require(record.get("kernel_policy") == policy, "kernel policy differs")
    if attention_backend is not None:
        actual_backend = record.get("attention_backend",
            record.get("provenance", {}).get("runtime", {}).get("attention"))
        _require(actual_backend == attention_backend, "full attention backend differs")
    _require(expected_row.get("target_gold_loaded") is False,
             "expected prompt-only calibration row")
    for field in ("identity", "benchmark", "stratum"):
        _require(record.get(field) == expected_row[field], field + " differs from membership")
    _require(not any(k in record for k in ("gold", "target_gold", "correct", "correctness",
                                           "accuracy", "target_answer")),
             "record contains target/outcome fields")
    _token_ids(record.get("input_ids"), "input_ids")
    _token_ids(record.get("generated_ids"), "generated_ids")
    if "input_ids" in expected_row:
        _require(record["input_ids"] == expected_row["input_ids"], "rendered input IDs differ")
    if "prompt_tokens" in expected_row:
        _require(len(record["input_ids"]) == expected_row["prompt_tokens"], "prompt length differs")
    tokens = record["generated_ids"]
    _require(len(tokens) <= 8192, "generation exceeds frozen budget")
    _require(isinstance(record.get("generated_text"), str), "generated_text missing")
    _require(type(record.get("truncated")) is bool, "truncated must be boolean")
    stop = record.get("stop_reason")
    if stop == "eos":
        _require(not record["truncated"] and record.get("terminal_token_id") == 248046
                 and tokens[-1] == 248046 and 248046 not in tokens[:-1], "invalid EOS stop")
    elif stop == "max_new_tokens":
        _require(record["truncated"] and record.get("terminal_token_id") is None
                 and len(tokens) == 8192 and 248046 not in tokens, "invalid budget stop")
    else:
        raise ValueError("unknown stop reason")
    _probe(record.get("p0"), len(record["input_ids"]) - 1, "p0")
    anchor = record.get("answer_anchor")
    _require(isinstance(anchor, dict), "answer_anchor missing")
    status = anchor.get("status")
    if status == "ok":
        index = anchor.get("token_index")
        _require(not record["truncated"] and type(index) is int
                 and 0 <= index < len(tokens) - 1, "answer anchor outside content IDs")
        _require(type(anchor.get("character_start")) is int and anchor["character_start"] >= 0,
                 "answer character position missing")
        _require(type(anchor.get("merged_marker")) is bool, "merged-marker status missing")
        spec = expected_row.get("answer_spec", {})
        allowed = (spec.get("values", []) if spec.get("kind") == "literal"
                   else spec.get("labels") or [x["label"] for x in spec.get("options", [])]
                   or expected_row.get("choice_labels")
                   or list(expected_row.get("allowed_letters", ""))
                   or list("ABCDEFGHIJ"[:len(expected_row.get("options", []))]))
        _require(anchor.get("value") in allowed, "anchor value outside task grammar")
        _probe(record.get("panswer"), len(record["input_ids"]) + index - 1, "panswer")
    else:
        _require(status in MISSING_STATUSES, "unknown answer missing reason")
        _require(record.get("panswer") is None, "missing anchor has substituted probe")
        _require(anchor.get("token_index") is None, "missing anchor has token index")
        _require((status == "truncated") == record["truncated"], "truncation reason differs")
    for field in ("resources", "provenance"):
        _require(isinstance(record.get(field), dict), field + " missing")
    return record


def _membership(rows):
    result = {}
    for row in rows:
        identity = row["identity"]
        _require(identity not in result, "duplicate membership identity: " + identity)
        result[identity] = row
    return result


def stable_shards(rows, count):
    """Canonical identity ordering, round-robin sharding independent of input order."""
    _require(type(count) is int and count > 0, "shard count must be positive")
    members = _membership(rows)
    result = [[] for _ in range(count)]
    for index, identity in enumerate(sorted(members)):
        result[index % count].append(members[identity])
    return result


def load_valid_records(paths, rows, policy):
    """Read explicit per-identity JSON paths; reject invalid/conflicting evidence.

    Identical copies across retained attempt roots are harmless. Missing members
    remain missing and can be scheduled by the caller; invalid records are not
    silently treated as absent.
    """
    members, result = _membership(rows), {}
    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            record = json.load(handle)
        identity = record.get("identity")
        _require(identity in members, "unexpected identity in " + str(path))
        validate_record(record, members[identity], policy)
        _require(identity not in result or result[identity] == record,
                 "conflicting duplicate identity: " + identity)
        result[identity] = record
    return result


def summarize_coverage(records_by_policy, rows):
    """Coverage by route/benchmark/stratum and exact joint position populations."""
    members = _membership(rows)
    routes = {}
    sets = {}
    for policy, records in records_by_policy.items():
        _require(policy in POLICIES, "unknown kernel policy")
        if not isinstance(records, dict):
            records = _membership(records)
        for identity, record in records.items():
            _require(identity in members, "unexpected summary identity")
            validate_record(record, members[identity], policy)
        p0 = set(records)
        answer = {identity for identity, record in records.items() if record["panswer"] is not None}
        sets[policy] = (p0, answer)

        def counts(identities):
            acquired = identities & p0
            located = identities & answer
            return {"expected": len(identities), "p0": len(acquired), "panswer": len(located),
                    "missing_acquisition": len(identities - p0),
                    "panswer_missing_reasons": dict(sorted(Counter(
                        records[i]["answer_anchor"]["status"] for i in acquired - answer).items()))}

        by_benchmark = {}
        by_stratum = {}
        for benchmark in sorted({r["benchmark"] for r in members.values()}):
            identities = {i for i, r in members.items() if r["benchmark"] == benchmark}
            by_benchmark[benchmark] = counts(identities)
            by_stratum[benchmark] = {stratum: counts({i for i in identities if members[i]["stratum"] == stratum})
                                    for stratum in sorted({members[i]["stratum"] for i in identities})}
        routes[policy] = {**counts(set(members)), "by_benchmark": by_benchmark,
                          "by_stratum": by_stratum, "p0_identities": sorted(p0),
                          "panswer_identities": sorted(answer),
                          "within_route_common_positions": sorted(answer)}
    common_p0 = set.intersection(*(s[0] for s in sets.values())) if sets else set()
    common_answer = set.intersection(*(s[1] for s in sets.values())) if sets else set()
    return {"routes": routes, "policies_compared": sorted(sets),
            "cross_route_common_p0": sorted(common_p0),
            "cross_route_common_panswer": sorted(common_answer),
            "all_routes_and_positions_common": sorted(common_answer),
            "complete_both_routes": set(sets) == set(POLICIES)
                and all(s[0] == set(members) for s in sets.values())}
