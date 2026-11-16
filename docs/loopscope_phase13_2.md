# 第13-2阶段：Gate A 独立适配运行说明

本页是可执行路径说明，不授予后续 GPU 权限。权威状态、科学合同分别见
`.planning/phase13_2/loopscope_phase13_2_control.md` 与同目录 `contract_v1` 文件。

## 固定环境与模型

Gate A 使用独立 Python 3.12 环境：
`/Users/singularity/Desktop/tflt_digai/资产/数据/phase13_2/venv_gate_a/bin/python`。
主依赖为 `torch==2.10.0 transformers==5.3.0 numpy==2.4.3 pyarrow==23.0.1 pytest==9.0.2`。
完整安装版本清单在外层 `资产/数据/phase13_2/model_metadata/environment_freeze.txt`。
项目旧 `[eval]` extra 固定旧 Transformers，不适用于本独立环境；不升级共享环境。

模型来源是用户指定 OSS Qwen3.5-4B 副本，未声明 HF revision；真实权重在 Gate A
没有下载或加载。详细 metadata、原生状态字段和 source release 证据见
`.planning/phase13_2/gate_a/model/SOURCE_PROFILE.md`。
实际实例入口为 `Qwen3_5ForConditionalGeneration`，文本 decoder 为
`model.model.language_model`，head 为 `model.lm_head`。32 层以三 linear 加一 full 重复。
Gate A CPU fixture 同时覆盖 CausalLM 与 ConditionalGeneration 的小随机混合模型。

运行显式 `enable_thinking=False`、`eos_token_id=[248046]`、`pad_token_id=248044`；
源 config 的 eos=248044 与 tokenizer 不一致，已由规划核实并批准上述覆盖。
不改源 config，不加第二 EOS 或字符串 stop。生成接口返回原始 IDs（含实际 EOS）、
`terminal_token_id` 和 `stop_reason`。本地不安装 fused linear kernels，使用 torch fallback；
GPU 环境若改变 kernel，必须在 B 重新验证该实际路径。

## 适配与探针接口

`phase13_2.adapter.HybridWindowAdapter(model,start,width=4,k=2,step=0.5)` 为 scoped
context manager。K/step 是工程测试参数，正式矩阵另由规划冻结。
首次窗口遍历走原生层循环并保存每层独立 mask、position、rotary 路由；窗口出口完成
其余 Euler 虚拟遍历，每次恢复相同历史 KV/conv/recurrent 状态，最后从原始窗口入口
stash 一次。外部层照常运行，不替换旧 wrapper，不改变旧谱算法。
缓存 flag 与逻辑长度在固定源码中均由数组计算，不自行增加 seen-token counter。
仅做 inference；调用者应处于 `torch.no_grad()` 且 `model.eval()`。

`RawBoundaryProbe(layers,norm,head)` 在原始 block 输出处取 B0..BL，对每层单次应用
真实 final norm/head；最后投影和原生 logits 闭合，然后用 float64 全词表 softmax 计算
逐题 H/KL。P0 为实际 prompt 最后有效 token，包含 template/special tokens。
`generate_native_with_p0` 使用 greedy 原生 cache 逐 token 生成，保存 P0 与原始 IDs；
`replay_answer_probe` 重新建原生 prompt cache、按同一 IDs 单 token replay 到答案预测位置。
两入口每题清空 Conditional 的 `rope_deltas`；不用一次 no-cache 长前缀替代增量 replay。
采集入口当前只支持单条无 padding，`logits_to_keep=1` 避免分配全时间维词表 logits。

Panswer 可执行语法**建议**由 `locate_answer` 实现，待 C 前规划冻结：
终止于 `Final answer: (X)`、`Answer: (X)` 或 `So the answer is (X).`；括号可省略，
boolean 任务内容为 `True/False`。字母范围来自每题 options/answer_spec。
语法与四任务现有提示闭合；不按新输出成绩选择解析器。不同显式承诺值、非终止承诺、
无承诺、token 边界不稳定均记 missing。当前保守将所有预算耗尽而未 EOS 的响应记 missing，
即使末尾看似完整；这是覆盖定义建议，须在采集前明确接受。
从原始 IDs 的 decoded prefixes 定位内容 token，不重编码；marker/内容合 token 则返回
该 token 的前一预测位置并记录 `merged_marker`。此 grammar 是探针定位，不代替最终评分；
GPQA/MMLU 严格格式与 LogiQA/BBH 历史语义评分的差异仍须正式生成前冻结。

## CPU 验证与 manifest

在 repo 根目录运行：

```bash
../资产/数据/phase13_2/venv_gate_a/bin/python -m pytest -q tests/test_phase13_2*.py
PYTHONPATH=src ../资产/数据/phase13_2/venv_gate_a/bin/python scripts/loopscope/phase13_2/build_manifests.py --help
```

数据准备只读历史身份/题面/示例和固定官方源；新 manifest 不含 target gold、旧 input_ids
或旧 rendered prompt。新 tokenizer 必须按保留的 `user_message` 重新渲染。
MMLU calibration 为同域 leave-one-out 4-shot，正式保留 5-shot；GPQA 从 Main448 抽20，
正式留428；BBH每任务从原正式64之外且排除 CoT 同题的集合抽5。PCG64 seed20261116，
源按 identity 排序，无放回抽样顺序写入 evidence。完整 build/verifier 命令及实际成员结果
由 `.planning/phase13_2/gate_a/data/` 证据给出。`scalar_macro` 对每题标量按冻结 stratum
及 benchmark 等权聚合；缺失 stratum 报不可估计，不能重新分权冒充四 benchmark 闭合。

LogiQA 经用户2026-11-16修订：官方 dev1569 原始行先剔除与正式256完整同题的6行，
得到1563候选，再按 canonical identity 排序用独立 PCG64(seed20261116)无放回抽256。
保持正式旧256不变；总校准366、总正式2143。源中两个重复 native ID 对应不同题面，
另有14对同内容不同ID，均保留原始行身份，不擅自去重；重复权重是数据局限。
原始冲突诊断永久保留，不把早期 verifier exit1 隐藏成一次成功。

## B 最早真实预检入口（尚未执行）

以下仅在 B 获得明确 GPU/环境/数据路径授权后运行；没有 scheduler 提交逻辑。

```bash
PYTHONPATH=src python scripts/loopscope/phase13_2/preflight.py \
  --checkpoint /authorized/local/Qwen3.5-4B \
  --eos-id 248046 --pad-id 248044 \
  --output /authorized/fresh-run/short_preflight.json
```

此命令加载本地 BF16 权重、检查 loading_info/32层结构、关闭 thinking、执行短 synthetic
native/P0/replay 和四相位 K1/K2 cache-first 检查，写计时、显存与明确局限。
输出是 engineering replay 位置，不是科学 Panswer 或校准数据。
原生 torch fallback、eager 路径的短测试估计含加载5–15分钟；并非测量。
初次建议至少24 GiB可用显存，48/80 GiB更利于长 prompt；实际显存/吞吐必须测量。
短路径通过后，B 仍需实际模板下的答案定位、代表性最长 prompt/激活、原生 step/logits
闭合和成本测量；不可用这个短输入配置正式 packing。所有非正式 debug/preflight 必须
遵守获权平台与小于30分钟限制。本阶段没有继承 SSH、HPC、GPU 或云写入权限。

Gate A 不运行正式推理、选窗、outcome 或评分，不声明真实4B/GPU路径通过。
