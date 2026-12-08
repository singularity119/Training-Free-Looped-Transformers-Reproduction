# 新Gate准备交接（未派发）

STATUS=DISPATCHED_PREPARATION_ONLY
EXECUTOR=01a1a597-cd74-79a2-89e9-2cff7647306e
SUBMISSION_AUTHORIZED=false
GPU_AUTHORIZED=false
SCOPE=18 groups, no lag1, wave1 Native/LoopK2/C2/A/B/B-MN

完整计划：/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gpqa_retest_plan_20261104/PLAN.md
机器合同：本交接目录plan_manifest.json；精确prompt：prompt_v1.txt。
按照 [$research-gate-orchestrator](/Users/singularity/.codex/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行，并读取references/protocol.md、quake-train技能。
正式绑定后仅做本地CPU实现与准备：模型精确revision来源闭合、官方cu121镜像+隔离Torch2.3.1方案、18组统一入口和按组逐题落盘、针对性CPU验证与待提交配置。禁止云提交（包括预检/CPU任务）、GPU、SSH/HPC、push、gold/评分；不得沿用已关闭Gate权限。模型下载或云资产写入如尚未包含在绑定授权中先交可执行方案，不自行启动大规模传输。保留旧dirty，不改protected core。
交付GPQA_RETEST_PREPARATION_FINAL回规划，说明实际完成/待GPU验证/未获授权的部分；下一步须用户解除不提交限制及规划exact授权。

## 2026-11-04 latest user override
User authorizes a NEW gpt-6-astra/high executor. Resource fixed: quota a100_agi_large_16, 8 A100 total, A100-8x-640G, single node. No expansion to 16 cards. Prior NO SUBMISSION restriction remains: local CPU preparation and read-only platform checks only; no cloud/GPU preflight or formal jobs.
Try official cu121 base with isolated torch2.3.1+cu121 and transformers4.51.3 first. If concretely incompatible and bounded repair fails, fallback is authorized to reg.docker.alibaba-inc.com/algorithm/quake:torch-2.10-cuda128-cudnn9-rocky9-train-v2.0 with torch2.10.0+cu128, transformers4.51.3 (previous observed Python3.12.13). Record reasons and evidence, no outcome-based selection, no mixing environments across groups. GPU-dependent validation stays pending until submission is explicitly authorized. Model exact-revision provenance requirement remains.

## 2026-11-04 选项来源索引澄清

规划直接核对phase11_data.py：原始options索引0为Correct Answer，option_source_indices只写入sealed侧车，可推导gold。因此采集/准备Gate不读、不重建该映射。保留既有gold-free pool的identity、source_index、choices原文、choice_labels与展示顺序；如需索引仅写displayed_choice_indices=[0,1,2,3]，不得将其命名为option_source_indices或冒称原来源映射。保留sealed映射的路径引用即可，后续获授权的评分Gate按identity读取并另存关联，不改原raw。不得按原seed重放permutation以绕过gold隔离；现有choices顺序原样使用，不重新shuffle。该澄清修正计划字段要求，不改变题目/选项/prompt/模型，现有禁止提交与gold访问边界保持。
