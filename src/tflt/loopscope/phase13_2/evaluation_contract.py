"""Frozen Gate E configuration and gold-free formal panel validation."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

COUNTS = {"mmlu_pro": 1203, "gpqa_main": 428, "logiqa2": 256, "bbh": 256}
WINDOWS = ((15, 19), (13, 17))
LEGACY = ".planning/phase13/mmlupro10_20261110/formal1_20261110024825/package/plan_manifest.json"
PANEL = ".planning/phase13_2/gate_a/data/membership_v2_logiqa256/formal.jsonl"
GROUPS = ("Native", "LoopK2", "C2", "A", "B", "B-MN", "K2_fixed_t0_lambda0.1",
          "K2_fixed_t0_lambda0.5", "K2_fixed_t0_lambda0.9", "K2_current_t_lambda0.1",
          "K2_current_t_lambda0.9", "LoopK3", "K3_fixed_t0_lambda0.1",
          "K3_fixed_t0_lambda0.5", "F3", "K3_current_t_lambda0.1",
          "K3_current_t_lambda0.5", "K3_current_t_lambda0.9")


def read_panel(path):
    with Path(path).open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if Counter(r["benchmark"] for r in rows) != COUNTS or len({r["identity"] for r in rows}) != 2143:
        raise ValueError("formal2143 membership/counts differ")
    forbidden = {"gold", "gold_letter", "target", "answer", "correct", "score", "input_ids"}
    for row in rows:
        if forbidden & row.keys() or row.get("target_gold_loaded") is not False:
            raise ValueError("panel must be gold-free and freshly tokenized")
        if not row.get("user_message"):
            raise ValueError("missing original prompt")
    if set(Counter(r["task"] for r in rows if r["benchmark"] == "bbh").values()) != {64}:
        raise ValueError("BBH four tasks must each have 64 members")
    return rows


def build_manifest(repo):
    repo = Path(repo)
    old = json.loads((repo / LEGACY).read_text())
    if tuple(g["group_id"] for g in old["groups"]) != GROUPS:
        raise ValueError("historical 18-group order differs")
    read_panel(repo / PANEL)
    windows = []
    for start, end in WINDOWS:
        configurations = []
        for g in deepcopy(old["groups"]):
            g.pop("wave", None)
            g.update(name=g["group_id"], h=None if g["k"] is None else 1 / g["k"],
                     window=None if g["k"] is None else [start, end],
                     cache_strategy="first", decode_mode="full", iteration_mode="block",
                     strategy="damped_euler", alpha=1, beta=0,
                     intervention_row="prefill_last_valid_non_special_or_current_decode",
                     fitting_rows="all_valid_non_special_prompt_rows", decode_refits=0,
                     direction_normalization="unit_right_singular_vector",
                     residual_centering=False, residual_row_normalization=False)
            if g["policy"] == "fixed_t0":
                g["schedule"] = "fit_t0_without_damping_then_reuse_t0"
            elif g["policy"] in ("current_t", "gap_limited", "joint_head", "own_counterfactual_matched_norm"):
                g["schedule"] = "prefill_fit_each_t_then_decode_reuse_same_t"
            else:
                g["schedule"] = "no_spectral_intervention"
            configurations.append(g)
        windows.append(dict(name=f"w{start}_{end}", window=[start, end],
                            population=2143, total_pairs=38574, configurations=configurations))
    return dict(schema="loopscope.phase13_2.gate_e.v1", windows=windows, panel=str(repo / PANEL),
                config_source=LEGACY, counts=COUNTS, model="Qwen3.5-4B", model_seed=old["model_seed"],
                model_dir="/jindofs_temp/users/270228/huggingface/Qwen/Qwen3.5-4B",
                model_source="user_OSS_copy_revision_unverified", kernel_policy="native_torch",
                attention_implementation="sdpa", dtype="bfloat16", enable_thinking=False,
                max_new_tokens=8192, do_sample=False, num_beams=1, batch_size=1,
                eos_token_id=[248046], pad_token_id=248044, target_gold_loaded=False,
                parsers={"mmlu_pro": "strict_B_terminal_v1", "gpqa_main": "strict_B_terminal_v1",
                         "logiqa2": "semantic_final_choice_v1", "bbh": "semantic_final_choice_v1"},
                parser_source="src/tflt/loopscope/phase13_2/evaluation_scoring.py",
                semantic_source=".planning/phase13/format_diagnosis/20261103_followup/diagnose.py:candidates + logiqa_bbh18_20261110/extract_prepare.py",
                parser_read_fields=["generated_text", "truncated", "identity", "config_name", "answer_spec", "options", "choice_labels"],
                semantic_review="Non-safe records require gold-free anonymous terminal-context review; unresolved commitment -> null",
                comparisons="spectral_vs_same_K_Loop; Loop_vs_Native; descriptive_only",
                primary_family="fixed_t0", selector_status="historical_D_ABSTAIN_user_prespecified_windows")
