# 第 13-2 阶段模型扩增实验方案 · Gemma 4 E4B-it / 12B-it

2026-11-19。目标是在两个冻结模型上独立检验同一套推理探针能否给出可复现的四层循环窗口，再由用户判断哪些窗口值得做四任务评测。本次执行范围到曲线、打分和用户核对。原 Qwen 13-2 已验收，本增量单独保存配置与结果。

## 模型与代码适配

源目录为 `oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/frozen_ckpts/google/`。两份 IT checkpoint 均走纯文本路径。加载时记录实际 revision、配置、模板、Transformers 版本及 attention backend。用 13-2 的任务正文和 CoT 约束，按各自模板重新分词，沿用 greedy、BF16、8192 新 token 上限和关闭显式 thinking 的意图，核实模板实际渲染、停止 token 和答案 marker。

| checkpoint 子目录 | 结构 | 选窗到 Loop 的适配重点 |
|---|---|---|
| gemma-4-E4B-it | gemma4，42 层，hidden 2560，逐层输入维度 256，512-token 滑窗，尾部 18 层共享 KV | 探针采 B0…B42。重复执行物理层时复用该层原生 per-layer input。画出共享 KV 生产层和消费层的依赖，包括依赖跨窗口边界的情况，区分当前前向共享张量与跨 token 的 cache。 |
| gemma-4-12B-it | gemma4_unified，48 层，hidden 3840，逐层输入维度 0，无跨层 KV 共享，1024-token 滑窗 | 探针采 B0…B48。单独绑定 Unified 文本 decoder，尊重局部和全局层各自的 KV 头数、尺寸、位置编码及 mask。预检长上下文显存和单样本生成。 |

两个模型均为五层 sliding attention 后接一层 full attention。旧代码位于 `src/tflt/loopscope/phase13_2/`。其中 `adapter.py` 显式绑定 Transformers 5.3.0、Qwen 类与 Qwen cache，Gemma 需要新的模块解析和缓存适配。`probe.py` 当前用 head(norm(x)) 投影，Gemma 须复现原生输出投影，包括 final logit softcap（配置值 30），用末层全词表 logits 与官方前向逐项对照。`selector.py` 含固定 32 层、33 边界及候选定义；逐层采集、聚合、selector、bootstrap、绘图和校验均按实测层数参数化，并用旧 Qwen 曲线回归原判定。

后续 Loop 沿用 cache-first。每个真实位置仅提交第一遍应保留的缓存状态，虚拟遍历从相同历史开始。适配预检使用短合成输入对齐原生/K1 的 prefill 和多步 decode，对 K2 检查重复遍历次数及缓存仅推进一次，覆盖滑窗截断、E4B 跨共享边界及窗外后续层读到的状态。选窗用 Native 轨迹，完整谱干预矩阵的实现及性能验证可在用户审图后展开。

## 探针、候选与交付

1. 沿用原 366 道冻结校准题及顺序。MMLU-Pro validation 70（同域留一、4-shot），LogiQA 2.0 dev 256，GPQA Main 留出的 20，BBH 四子任务各 5。沿用既有隔离清单，目标答案不进入采集或选窗。每模型采 366 条 Native 轨迹，两模型共 732 条；默认每模型先固定一条验证通过的原生 attention 路径。
2. 每条轨迹取 P0（最后一个有效 prompt token）和 Panswer（预测模型自己最终答案首内容 token 的位置）。后者按原始 token 和原生增量 cache 回放定位。保留错答，记录截断、格式歧义、模板控制符和缺失原因。给出全量 P0、可定位 Panswer 和共同样本上的配对比较。
3. 每个位置逐层算全词表 entropy 和 KL(p层‖p末层)。四层宽、0-based 半开区间。建议按旧阶段中央层段的相对深度将 B10…B22 映射到新深度，两端取最近整数并固定取整规则，枚举完全落入该区间的四层窗。在读曲线前固定候选列表，标记 full/sliding 组成、E4B 共享区和供给层依赖。所有候选均可用 Native 轨迹打分；另外标注 Loop 可执行性。若规划认为需要改变科学候选范围或阈值，先问用户。
4. 复用 V3.1 的共同转折、净变化、Q 门槛、分层 bootstrap（2000 次）与稳定性规则。MMLU-Pro 域内聚合后等权、BBH 子任务等权、合并四 bench 各 1/4。P0/Panswer 独立出结论，覆盖差异另报。原规则无法选中时保留弃权，并展示各候选分数、失败条件和诊断排名。
5. 每模型交五张主图（四 bench 各一、合并一），共十张；每图并列双位置的 H/KL、标注层号、候选窗和逐层不确定性。附可复画曲线表、候选逐窗评分表、覆盖分母和共同样本对照。两模型分列，说明双位置是否支持同一窗口。

## 分工与用户核对

复用原 13-2 规划及 A/B/C/D 执行线程，依次负责模型与数据适配、真实权重预检、校准轨迹、绘图打分。规划线程落实物理资源、环境可用性和必要的实现选择；已有 Qwen 专属的四后端组合不机械复制。出现科学口径或资源授权不清，直接向用户确认。两模型交付可以独立进行。

规划线程收到曲线和评分后先交用户核对。用户核对完成后再提出 18 组 × 四 bench 的窗口和资源建议，正式矩阵另行获准后交原 E 线程。原正式面板共 2143 道（GPQA 428、MMLU-Pro 1203、LogiQA 256、BBH 256）。本次不启动正式面板生成或评分。

模型配置依据为 Google 发布的 [E4B-it](https://huggingface.co/google/gemma-4-E4B-it/blob/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c/config.json) 和 [12B-it](https://huggingface.co/google/gemma-4-12B-it/blob/43c9d014b231474fa7212dbb48a762566c2b255d/config.json)。历史口径见同目录 `loopscope_phase13_2_contract_v1.md` 和 `loopscope_phase13_2_final_audit.md`。
