"""Configuration names and batch-level provenance for the history table."""
import re

from prepare import D4, D10, D13, G_RUN, HERE, OLD, P13, REPORT11, read


I = "Qwen3-4B-Instruct-2507"
Q = "Qwen3-4B"
T = "Qwen3-4B-Thinking-2507"
PINNED = "cdbee75f17c01a7cc42f958dc650907174af0554"
OSS_COPY = "UNVERIFIED_OSS_COPY"
P11 = P13.parent / "phase11"
HPC = "/hpc2hdd/home/xhuang225/workspaces/training_free_looped_transformers_loopscope/"
HISTORY = REPORT11 / "gpqa-results-inventory-20261022T103636"
INVENTORY = REPORT11 / "gate-d13-inventory-assistant-20261022"
PHASE14 = "Phase14-训练终点448"
OLD448 = "Phase13-旧prompt448"
OLD128 = "Phase13-首轮128"
COMMON = "Phase13-共同426"
NEW448 = "Phase13-新prompt448"
TRIO = ("native", "current_t_k2_l05", "fixed_t0_k3_l09")
ARMS = ("Native", "LoopK2", "C2", "A", "B", "B-MN")
STANDARD = "原版 CoT"


def grid_config(cell):
    if cell == "gpqa_main-q4-native":
        return 0, "native", ""
    match = re.fullmatch(
        r"gpqa_main-q4-w15-18-k([23])-(?:loop|online-(fixed-t0|current-t|lag1)-lambda(0\.[159]))",
        cell,
    )
    if not match:
        raise ValueError(f"Unknown canonical GPQA configuration: {cell}")
    k, direction, strength = match.groups()
    return int(k), direction.replace("-", "_") if direction else "loop", strength or ""


def grid_names(cell):
    k, key, strength = grid_config(cell)
    if not k:
        return key
    return f"{key}_k{k}_lambda{strength}" if strength else f"loop_k{k}"


def policy(cell):
    if cell.startswith("gpqa_main-"):
        k, key, strength = grid_config(cell)
        return k, key, f"λ={strength}" if strength else "", ""
    if cell.lower() in {"native", "cot_native", "direct_native"}:
        return 0, "native", "", ""
    if cell in {"A", "B", "B-MN", "C2", "F3"}:
        return {
            "A": (2, "gap_limited", "λ₀=0.5", ""),
            "B": (2, "joint_head", "γ=1", ""),
            "B-MN": (2, "own_counterfactual_matched_norm", "γ=1", ""),
            "C2": (2, "current_t", "λ=0.5", ""),
            "F3": (3, "fixed_t0", "λ=0.9", ""),
        }[cell]
    if cell in {"CE", "SP", "FROB"}:
        return 0, "checkpoint", cell, ""
    if cell.startswith(("cot_", "direct_")):
        m = re.fullmatch(r"(?:cot|direct)_(loop|current|fixed)_k([23])(?:_(full|prefill))?", cell)
        key, k, scope = m.groups()
        strengths = {"loop": ("loop", ""), "current": ("current_t", "λ=0.5"),
                     "fixed": ("fixed_t0", "λ=0.9")}
        return int(k), *strengths[key], scope or ""
    m = re.search(r"k([23])", cell, re.I)
    if not m:
        raise ValueError(f"Unknown GPQA configuration: {cell}")
    k = int(m[1])
    keys = [key for key in ("loop", "current_t", "fixed_t0", "lag1") if key in cell.lower()]
    if len(keys) != 1:
        raise ValueError(f"Unknown GPQA configuration policy: {cell}")
    strength = re.search(r"lambda([0-9.]+)$", cell, re.I)
    if strength:
        strength = strength[1]
    elif cell.endswith("_l05"):
        strength = "0.5"
    elif cell.endswith("_l09"):
        strength = "0.9"
    return k, keys[0], f"λ={strength}" if strength else "", ""


LABELS = {
    "native": "Native 无循环",
    "loop": "普通 Loop",
    "current_t": "current_t 谱衰减",
    "fixed_t0": "fixed_t0 谱衰减",
    "lag1": "lag1 谱衰减",
    "gap_limited": "谱间距限幅 gap_limited",
    "joint_head": "联合头部谱滤波 joint_head",
    "own_counterfactual_matched_norm": "本臂反事实匹配范数",
    "checkpoint": "训练终点 checkpoint-487",
}
POLICY_ORDER = list(LABELS)


def display(k, key, strength, scope):
    suffix = {"prefill": "仅 prefill 衰减", "full": "全程衰减", "": ""}[scope]
    return " · ".join(filter(None, (f"K{k}" if k else "", LABELS[key], strength, suffix)))


def entries(include_phase14=True):
    inventory = read(INVENTORY / "configuration_inventory.json")
    grid = read(D4 / "manifest.json")["cells"]
    ret = read(G_RUN / "plan_manifest.json")
    d5 = read(HISTORY / "D5-GPQA-only.json")["cells"]
    rows = []

    def add(batch, cells, model, budget, prompt, platform, source, *, expected=448,
            membership="完整面板", missing="", revision=None, decoding="greedy", seed=""):
        for cell in cells:
            k, key, strength, scope = policy(cell)
            n = expected[cell] if isinstance(expected, dict) else expected
            rows.append(dict(batch=batch, cell=cell, configuration=display(k, key, strength, scope),
                             k=k or "", policy=key, strength=strength, scope=scope,
                             model=model, model_revision=revision or (PINNED if platform == "HPC2" and model == I else OSS_COPY),
                             max_new_tokens=budget, prompt=prompt, platform=platform, decoding=decoding,
                             runtime_seed=seed, expected_n=n, membership=membership,
                             source=str(source), missing_source=missing))

    add("D/2048", [x["cell_id"] for x in inventory["D-2048-S0.json"]], I, 2048, STANDARD, "HPC2",
        HISTORY / "D-2048-S0.json", missing="D-2048-S0.json 的 closure.raw_roots；D2 是同一原文的 S1 视图",
        seed=20261008)
    add("D3 pilot", inventory["D3"]["cell_counts"], I, 8192, STANDARD, "HPC2",
        P11 / "gate_d3_pilot98_compressed_closure.json",
        expected=inventory["D3"]["cell_counts"], membership="不平衡 pilot",
        missing=HPC + "runs/ 中 pilot98 closure 的 attempts[].run_root；98 条实际生成，原计划 336 对")
    add("D4", [x["cell"] for x in grid], I, 8192, STANDARD, "HPC2", D4 / "manifest.json", seed=20261008)
    for i, seed in ((1, 20261014), (2, 20261015)):
        add(f"D5 repeat{i}", [x["cell_id"] for x in d5 if x["repeat"] == i], I, 8192, STANDARD, "HPC2",
            HISTORY / "D5-GPQA-only.json", seed=seed,
            missing=HPC + "artifacts/phase11-gate-d5-20261014T031414Z/closure-attempt1/{closure.json,predictions.jsonl} 对应 raw roots")
    add("D5 reference0", [x["cell_id"] for x in d5 if x["repeat"] == 0], I, 8192, STANDARD, "HPC2",
        D4 / "manifest.json", membership="复用 D4 同配置，不重复评分", seed=20261008)
    for prefix, prompt in (("cot_", STANDARD), ("direct_", "直接作答")):
        add("D6", [x["cell"] for x in inventory["D6"] if x["cell"].startswith(prefix)],
            I, 8192, prompt, "HPC2", HISTORY / "D6-fresh12.json", seed=20261015,
            missing=HPC + "runs/phase11-gate-d6-20261015T033000Z；CoT Native 为 full 与 prefill 共用")
    add("D8", TRIO, Q, 32768, "原版 thinking 开启", "HPC2", HISTORY / "D8-original-thinking.json",
        missing=HPC + "artifacts/phase11-gate-d8-20261020T033700Z/closure-20261021T0203/closure.json 对应 raw roots",
        decoding="sampling T=.6 / top_p=.95 / top_k=20", revision="见 D8 源汇总")
    add("D9", TRIO, Q, 32768, "原版 thinking 开启", "灵境 H20", D13 / "sealed/D9-raw",
        decoding="sampling T=.6 / top_p=.95 / top_k=20")
    add("D10", TRIO, T, 8192, "Thinking2507 CoT", "灵境 H20", D10 / "sealed/D10-raw")
    add("D11", TRIO, I, 8192, STANDARD, "灵境 A100", D13 / "sealed/D11-raw")
    add("D12", TRIO, Q, 32768, "原版 thinking 关闭", "灵境 H20", D13 / "sealed/D12-raw")
    add("D14", TRIO, T, 32768, "Thinking2507 CoT", "灵境 H20", HERE / "D14_fetch.jsonl")
    add(OLD448, ARMS, I, 8192, "旧 CoT prompt", "灵境 A100", OLD / "final_verification/blind_extractions.jsonl")
    add(OLD128, ARMS, I, 8192, "旧 CoT prompt", "灵境 A100", OLD / "reuse_mapping.json",
        expected=128, membership="旧 prompt 448 的原始 128 题子集")
    add(COMMON, ARMS, I, 8192, "旧 CoT prompt", "灵境 A100",
        P13 / "gpqa_common_score/20261103_common_snapshot/members.json",
        expected=426, membership="旧 prompt 448 的共同覆盖子集")
    add(NEW448, [x["group_id"] for x in ret["groups"]], I, ret["max_new_tokens"], ret["prompt_version"],
        "灵境 A100", G_RUN / "canonical_local_index.jsonl")
    if include_phase14:
        add(PHASE14, ("CE", "SP", "FROB"), I, 8192, "训练终点专用 CoT prompt", "灵境 A100",
            HERE / "Phase14_fetch.jsonl", revision="三种训练终点；基座 UNVERIFIED_OSS_COPY")
    return sorted(rows, key=lambda x: (list(dict.fromkeys(y["batch"] for y in rows)).index(x["batch"]),
                                       x["prompt"], x["k"] or 0, POLICY_ORDER.index(x["policy"]),
                                       x["strength"], x["scope"]))
