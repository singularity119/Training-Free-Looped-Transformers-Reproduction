# GATE_A_FINAL_AUDIT

日期：2026-11-16。Result：AUDIT_REQUESTED。请求规划决定 PASS；执行器不自行裁决。

- Phase/Gate：13-2 / A。
- Executor：01a1e47f-16f5-7263-a2f2-6ddd5335028b。
- Planning recipient：01a1e477-3590-7042-ae01-13cb36a554ea。
- 工作区：`/Users/singularity/Desktop/tflt_digai/tflt`，branch `loopscope`。
- 授权基点：`8865d6c92d788ab76cbea030b9fde533c8fea14b`。
- 最终 commit：`b1cbaeee5e646b39c6baf0facb6a9738d62a284b`，本地 ahead 1，未 push。
- 原 tracked dirty `.planning/README.md`、`.planning/phase11/loopscope_phase11_control.md`、
  `AGENTS.md`、`PROJECT_MEMORY.md` 仍保留且未提交；历史未跟踪资产未清理。
  规划拥有的本阶段 control/contract/plan/handoff 没有由执行器修改。

## 三项出口证据

1. 数据身份/示例隔离：`data/membership_v2_logiqa256/{calibration.jsonl,formal.jsonl,membership.json}`。
   校准366=MMLU70+LogiQA256+GPQA20+BBH20；正式2143=1203+256+428+256。
   独立回读 verifier exit0，跨集合 identity 和规范化题面/选项重叠均0；运行记录无target gold
   和旧input_ids。MMLU LOO4-shot与正式5-shot差异记录；BBH排除正式和CoT同题；
   GPQA20/428严格分割。LogiQA按用户最新合同排除6后独立PCG64抽256。
   `data/isolation_closure_v2.json` 含6对完整题面/选项和双方source-row、源重复说明。
   抽中LogiQA256内有2对同题，按合同保留；不宣称366个完全不同题面。
2. CPU混合缓存与双位置：最终 `python -m pytest -q tests/test_phase13_2*.py` 为
   **28 passed in 4.45s，exit0**，无skip。真实随机Qwen3.5 CausalLM/ConditionalGeneration
   小模型覆盖四相位width4、KV/conv/recurrent与computed flag回滚、stash单次提交、连续decode、
   题间清理、hook移除、native full/cached闭合、P0末层投影、增量Panswer replay logits。
   合token/字母/boolean/缺失/截断/EOS与等权macro另有针对性fixture。
3. 环境/源码与后续路径：`model/SOURCE_PROFILE.md`，固定Transformers5.3.0、Torch2.10.0；
   OSS config/index/tokenizer/template小文件实读，32层/24linear+8full；实际嵌套路径、状态字段、
   原地更新、mask路由已绑定。`scripts/loopscope/phase13_2/preflight.py` 是B获权后最早真实
   synthetic CUDA命令；仅完成语法和CLI检查，未加载4B。真实显存/吞吐/成本仍由B实测。

## 代码与验证命令

单一提交只新增10文件：`src/tflt/loopscope/phase13_2/{__init__,adapter,data,probe}.py`，
`scripts/loopscope/phase13_2/{build_manifests,preflight}.py`，
`tests/test_phase13_2_{adapter,data,probe}.py`，`docs/loopscope_phase13_2.md`。
旧wrapper/cache/phase11/phase13 runtime均只读。模型、数据、环境和证据未提交Git。

工作目录为repo根；解释器为
`../资产/数据/phase13_2/venv_gate_a/bin/python`，完整依赖freeze在
`../资产/数据/phase13_2/model_metadata/environment_freeze.txt`。

```bash
git status --short --branch
git rev-parse --show-toplevel
git branch --show-current
git rev-parse HEAD
git merge-base --is-ancestor 4f59bd93eca4da3cbf458a93508f91c5b23912bc HEAD
git merge-base --is-ancestor 8865d6c92d788ab76cbea030b9fde533c8fea14b HEAD
../资产/数据/phase13_2/venv_gate_a/bin/python -m pytest -q tests/test_phase13_2*.py
PYTHONPATH=src ../资产/数据/phase13_2/venv_gate_a/bin/python scripts/loopscope/phase13_2/build_manifests.py --verify-dir .planning/phase13_2/gate_a/data/membership_v2_logiqa256
../资产/数据/phase13_2/venv_gate_a/bin/python -m py_compile scripts/loopscope/phase13_2/preflight.py
PYTHONPATH=src ../资产/数据/phase13_2/venv_gate_a/bin/python scripts/loopscope/phase13_2/preflight.py --help
git diff --cached --check
git commit -m "Add phase13-2 hybrid adapter and isolated dual-probe data preparation"
```

上述最终检查/提交均exit0；构造命令和source paths见`data/README.md`。
无需完整项目回归，没有重算旧预测或重跑旧Gate。

## 失败与修复、规划决定

- 初始官方dev全量与固定正式256存在6同题，原verifier正确exit1；
  `data/source_membership_diagnosis_v1.json`保留。用户通过规划修订为剔6后抽256，执行器
  重读更新合同才构造v2，GPQA/BBH原draw未变。
- v2 JSONL首次回读exit1：GPQA原题含U+2028，splitlines误拆成2145段而实际LF记录2143。
  修复reader为按LF切分，新增回归测试；题面、manifest字节与成员未改，最终回读exit0。
- 源config eos248044实际是pad，与tokenizer eos248046冲突。规划直接核对后冻结
  单EOS248046/pad248044；源config不改，无第二EOS/字符串stop。接口保存原始IDs与停止原因。
- 网络获取改用明确OSS endpoint和固定版本镜像安装；未下载完整权重、未改共享环境。

## 局限与下一Gate需要冻结的项目

CPU fixture证明工程正常路径，不证明真实4B/BF16/CUDA或融合kernel通过。
独立adapter没有移植或重命名旧fixed_t0/A/B谱算法；正式矩阵在D前后冻结。
准备的preflight只用短synthetic输入，不能作为正式packing/长序列显存依据。
原权重index含MTP，v5.3.0原生类不执行MTP；B保存loading_info核验真实加载。

Panswer可执行grammar建议与四任务提示对齐；C前仍需规划冻结。当前实现把预算耗尽且未EOS
的响应一律记missing（即使末尾看似完整），这是保守覆盖建议，应明确接受或修订后再采集。
不同显式承诺值记ambiguous，错误答案不排除；不以gold补anchor。采集为单条无padding。
该grammar不代替正式评分；GPQA/MMLU严格格式和LogiQA/BBH历史语义口径差异已披露。

正式GPU/SSH/VPN/云写入/push、真实权重生成、正式outcome、评分和Gate B均未执行或进入。

## 委派与投递

三个窄子任务分别做数据合同、只读模型源码/隔离环境、双位置接口；无嵌套委派，子任务没有
Git整合、GPU、远端写入或终态权限。绑定执行器审阅并运行最终28项测试、独立回读manifest，
完成唯一commit与本终态投递。投递成功工具响应另存`TERMINAL_DELIVERY.md`；本文件不是
规划PASS裁决。
