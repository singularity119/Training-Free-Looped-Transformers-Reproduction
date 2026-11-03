"""Frozen Phase13 panel and six-arm generation interface; no scoring or gold IO."""
from collections import Counter
import json
from pathlib import Path

from .phase12_pipeline import MODEL, REVISION, MAX_NEW_TOKENS, MAX_LENGTH, EOS_IDS, SAMPLING

ARMS = ("Native", "LoopK2", "C2", "A", "B", "B-MN")
STRATA = {"gpqa_main": 128, "logiqa2": 256,
          "logical_deduction_five_objects": 64, "tracking_shuffled_objects_five_objects": 64,
          "boolean_expressions": 64, "date_understanding": 64}
GPQA_POOL_SOURCE = "/jindofs_temp/users/557030/tflt/phase11/d11/20261021T185735Z/inputs/formal/instruct-pool.json"
GPQA_ID_PREFIX = "github:idavidrein/gpqa@56686c06f5e19865c153de0fdb11be3890014df7:dataset/gpqa_main.csv:"
# The original development panel's eight GPQA diagnostic identities, unchanged.
GPQA_DETAILED_SOURCE_INDICES = (1, 9, 10, 12, 20, 28, 30, 35)
PANEL_MODES = ("development640", "gpqa_full448")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def selected_cells():
    return {arm: dict(arm=arm, model=MODEL, revision=REVISION, tokenizer_revision=REVISION,
        k=None if arm == "Native" else 2, window=None if arm == "Native" else [15, 18],
        alpha=1.0, beta=0.0, h=None if arm == "Native" else .5,
        iteration_mode="block", cache_strategy="first", decode_mode="full",
        direction_policy=None if arm == "Native" else "current_t",
        lambda0=.5, gamma=1.0, max_new_tokens=MAX_NEW_TOKENS,
        sampling=dict(SAMPLING), dtype="bfloat16", batch_size=1) for arm in ARMS}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_panel(path, panel_mode="development640"):
    require(panel_mode in PANEL_MODES, "unknown panel mode")
    panel = read_jsonl(path)
    if panel_mode == "gpqa_full448":
        require(len(panel) == 448, "expected full GPQA Main448 panel")
        require([p["panel_index"] for p in panel] == list(range(448)), "GPQA panel order differs")
        require([p["source_index"] for p in panel] == list(range(448)), "GPQA source order differs")
        require(all(p["stratum"] == "gpqa_main" for p in panel), "GPQA-only panel required")
        require([p["identity"] for p in panel] == [GPQA_ID_PREFIX + str(i) for i in range(448)],
                "GPQA full-source identities differ")
        require([p["detailed_diagnostic"] for p in panel] ==
                [i in GPQA_DETAILED_SOURCE_INDICES for i in range(448)],
                "original eight GPQA diagnostic identities differ")
        return panel
    require(len(panel) == 640 and len({p["identity"] for p in panel}) == 640, "expected 640 unique identities")
    require([p["panel_index"] for p in panel] == list(range(640)), "panel order differs")
    require(dict(Counter(p["stratum"] for p in panel)) == STRATA, "panel strata differ")
    for stratum in STRATA:
        rows = [p for p in panel if p["stratum"] == stratum]
        require([p["source_index"] for p in rows] == sorted({p["source_index"] for p in rows}), "source order differs")
        require([p["detailed_diagnostic"] for p in rows] == [i < 8 for i in range(len(rows))], "48 diagnostic identities differ")
    return panel


def assignments(panel, world_size=1, rank=0, pairs=None):
    """Select explicit frozen pairs before disjoint, canonical-order sharding.

    ``pairs`` is an optional JSON list of panel_index/identity/cell_key records.
    It is used for preflight, formal canaries and missing-pair fresh attempts.
    """
    require(type(world_size) is int and world_size > 0 and 0 <= rank < world_size, "invalid sharding")
    work = [(p, arm) for p in panel for arm in ARMS]
    if pairs is not None:
        require(isinstance(pairs, list) and len(pairs) > 0, "pair selection must be a nonempty list")
        by_index = {p["panel_index"]: p for p in panel}
        selected = set()
        for pair in pairs:
            require(isinstance(pair, dict), "pair selection record must be an object")
            index, arm = pair.get("panel_index"), pair.get("cell_key")
            require(type(index) is int and index in by_index, "selected panel index missing")
            require(pair.get("identity") == by_index[index]["identity"], "selected identity differs")
            require(arm in ARMS, "selected arm differs")
            key = (index, arm)
            require(key not in selected, "duplicate selected pair")
            selected.add(key)
        work = [(p, arm) for p, arm in work if (p["panel_index"], arm) in selected]
    return [pair for i, pair in enumerate(work) if i % world_size == rank]


def load_selected_inputs(panel, inference_dir, gpqa_pool):
    """Use the original full shuffled GPQA pool; never rebuild/shuffle a subset."""
    from .phase11_instruct2507 import validate_pool
    pool = json.loads(Path(gpqa_pool).read_text())
    validate_pool(pool)
    require(not pool.get("engineering_synthetic") and len(pool["rows"]) == 448, "exact Main448 pool required")
    gpqa = pool["rows"]
    require([r["source_index"] for r in gpqa] == list(range(448)), "GPQA original source order differs")
    sources = [dict(r, benchmark="gpqa_main") for r in gpqa]
    if any(p["stratum"] != "gpqa_main" for p in panel):
        root = Path(inference_dir)
        sources += read_jsonl(root / "logiqa2.jsonl") + read_jsonl(root / "bbh.jsonl")
    by_id = {r["identity"]: r for r in sources}
    require(len(by_id) == len(sources), "source identity collision")
    result = []
    for p in panel:
        require(p["identity"] in by_id, "frozen panel identity missing from exact source")
        row = by_id[p["identity"]]
        require(not {"target", "gold", "answer", "solution", "correct", "score"}.intersection(row), "gold/outcome field in input")
        require(row["source_index"] == p["source_index"] and row["task"] == p["stratum"], "source identity/index/task differs")
        result.append(dict(row, **p))
    return result


def prepare_row(row, tokenizer):
    from .phase12_pipeline import prepare_row as prepare_chat
    if row["stratum"] != "gpqa_main":
        return prepare_chat(row, tokenizer)
    from .phase11_data import render_generation_prompt
    content = render_generation_prompt({"question": row["question"], "options": row["choices"], "category": row["subject"]})
    prepared = prepare_chat(dict(row, user_message=content), tokenizer)
    require(prepared["prompt"] == row["prompt"] and prepared["input_ids"] == row["input_ids"], "restored GPQA prompt/tokenizer projection differs")
    return prepared


def extract(row, text):
    if row["stratum"] == "gpqa_main":
        from .phase11_s2 import extract_s2
        return dict(extract_s2(text), parser="phase11_s2.extract_s2")
    from .phase12_scoring import extract as extract_v1
    return dict(extract_v1(row, text), parser="phase12_scoring.extract.v1")


def loop_config(arm, runtime):
    from tflt.config import LoopConfig
    require(arm in ARMS and arm != "Native", "Native has no loop configuration")
    return LoopConfig(model_alias=MODEL, window=(15, 18), k=2, iteration_mode="block",
        strategy="damped_euler", alpha=1.0, beta=0.0, cache_strategy="first", decode_mode="full",
        residual_transform=runtime)


def acquire(torch, model, tokenizer, row, arm, layer_calls_class):
    from contextlib import nullcontext
    from tflt.wrapper import looped_model
    from .phase11_adapter import generation_forward_context
    from .phase11_accuracy import termination
    from .phase13_runtime import Phase13Runtime
    require(arm in ARMS, "unknown Phase13 arm")
    tokens = row["input_ids"]
    require(tokenizer.encode(row["prompt"], add_special_tokens=False) == tokens, "prompt/tokenizer differs")
    require(len(tokens) + MAX_NEW_TOKENS <= MAX_LENGTH, "untruncated context overflow")
    runtime = None if arm == "Native" else Phase13Runtime(arm, detailed=row["detailed_diagnostic"])
    manager = nullcontext() if runtime is None else looped_model(model, loop_config(arm, runtime))
    inputs = torch.tensor([tokens], dtype=torch.long, device=model.device)
    calls = layer_calls_class(model)
    try:
        with manager, generation_forward_context(model, runtime, row["identity"], tokens,
                attention_mask=[1] * len(tokens), special_ids=tokenizer.all_special_ids,
                pad_token_id=tokenizer.pad_token_id) as lifecycle:
            generated = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                pad_token_id=tokenizer.pad_token_id, **SAMPLING, max_new_tokens=MAX_NEW_TOKENS,
                eos_token_id=list(EOS_IDS))[0].tolist()
        require(generated[:len(tokens)] == tokens, "generation changed prompt")
        ids = generated[len(tokens):]
        text = tokenizer.decode(ids, skip_special_tokens=True)
        proof = calls.validate({"arm": "Native" if runtime is None else "Loop", "k": 2}, lifecycle)
        # The old call counter's Online flag is not a Phase13 diagnostic contract.
        proof.pop("spectral_runtime_created", None)
        proof.pop("direction_fitting_enabled", None)
        proof.update(prefill_count=lifecycle["prefill_count"], decode_count=lifecycle["decode_count"],
                     cache_growth_closed=True, last_cache_length=lifecycle["forwards"][-1]["cache_length_after"])
        return dict(raw_completion=text, generated_token_ids=ids,
            generated_text_with_special_tokens=tokenizer.decode(ids, skip_special_tokens=False),
            extraction=extract(row, text), runtime_evidence=proof,
            diagnostics={"status": "NOT_APPLICABLE_NATIVE_NO_LOOP", "prefill": [], "decode": None}
                if runtime is None else runtime.summary(),
            **termination(ids, EOS_IDS, MAX_NEW_TOKENS))
    finally:
        calls.close()
