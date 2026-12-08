COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR

# Gate D — Scoring-and-Conclusion

按照 [$research-gate-orchestrator](/Users/singularity/.codex/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行；实际读取skill/protocol。exact executor见control，标题第13阶段-Gate D-LoopScope-Scoring-and-Conclusion。规划收件01a19b71-a6dc-7bb1-aaba-c3e385861a4c；唯一GATE_D_FINAL_AUDIT/真正BLOCK须确认送达，否则给TERMINAL_DELIVERY_UNCONFIRMED。不自判PASS，不跨Gate。全部执行Astra/low，结束不归档。

Repo /Users/singularity/Desktop/tflt_digai/tflt，branch loopscope，base bf308cecf7551a66615523d5b446416d57549d9b。先读适用AGENTS/new_device_handoff、phase13 plan/control、A/B/C acceptance、C FINAL_AUDIT。保护5项旧tracked dirty和全部历史untracked，不reset/stash/收录无关文件。C PASS且3840 sealed构成gold解封准入。

## 输入与权限

唯一预测输入 .planning/phase13/gate_c/full16_20261102T145828Z/verification/blind_extractions.jsonl，raw按每条精确指针只读；640身份与48诊断来自gate_a/panel.jsonl。全部提取已冻结，不再提取/修预测/语义复核/按gold消歧，不读取旧人工裁决替换结果。

现授权读取本阶段640身份对应gold：LogiQA/BBH的Phase12 gate_a_20261026T0910Z/package/scoring及其精确OSS映射；GPQA Main448 D11原始prepared pool配套gold，经历史closure/alignment定位只读既有本地/OSS来源。允许读取完整gold文件以按identity筛选，但只评分冻结面板；原448选项shuffle20261008映射必须核对，不能重新shuffle128或拿原CSV位置直接当当前答案。记录第一次gold访问时间、来源、映射及完整性。找不到exact gold或映射不闭合报规划，继续独立诊断/报告，不猜答案。

可使用既有凭据OSS只读精确gold/元数据，不递归无关父目录、不获取模型权重。禁止GPU/新推理/云任务/调度操作/HPC/SSH/VPN。代码写仅src/tflt/loopscope/phase13*scor*.py或phase13*analysis*.py、scripts/loopscope/phase13*score*.py及phase13*analy*.py、tests/test_phase13*score*.py；证据.planning/phase13/gate_d/<fresh>/，人类报告/表/逐题结果放外层资产/报告/phase13/gate_d_<fresh>/。不改C封存、旧phase9–12、protected core或规划文件。文本apply_patch，可本Gate单目的本地commit，无push。可上传最终报告到OSS users/557030/tflt/phase13/gate_d/<fresh>/新前缀，凭据不写文件。

## 冻结评分统计

GPQA extract_s2、LogiQA/BBH strict phase12_scoring.extract v1，直接用sealed答案。格式失败保留分母计错并独列，不将其当基础设施缺失；若发现missing/invalid不得填0糊过，回报矛盾。全部640×6，GPQA128、LogiQA256、BBH四任务各64，BBH固定四任务等权macro主、micro附列。报告各组N/C/协议准确率、提取率、失败类型、截断/tokens/成本。

三基准各A-Loop、A-C2、B-Loop、B-C2、B-BMN，共15双侧比较一个Holm family alpha.05。paired percentile bootstrap10000，seed20261102；GPQA/LogiQA exact McNemar；BBH固定四任务内逐题交换，macro双侧Monte Carlo100000，加一修正，seed20261103。每比较重置PCG64种子，任务顺序按plan四任务；bootstrap在各固定任务内抽样，CI pointwise。逐题W→R/R→W与点差闭合，Loop-Native描述性，禁止池化总准确率或挑任务最高值。

2226/3840提取失败已知，LogiQA仅9/1536提取成功。报告必须把提取率放在准确率同表，不将格式驱动的极低分解释为语义能力低或方法无效；不能只在脚注写局限。即使p值显著，也只对应冻结输出协议。已有v1/v2局限不授权此Gate换parser或新增宽松主结果。可从封存raw选择预先规则的少量示例说明格式差异（按stratum/状态首条，避免挑选有利样本），只展示原文与规则，不做新的人工正确性裁决。

## 诊断与结论

全量适用组汇总s1/s2/gap/top1能量、A有效lambda、B active rank/tau、目标投影/干预量/前后范数；48题loop×5的实际前后谱及t0→t1稳定性分开，Native N/A。头部主角固定t0 gamma1秩、退化null保持。按原指标作描述与配对变化；关联到correctness属于探索性，不作因果或独立泛化宣称，不追加网格或按结果挑阈值。区分Loop自身损失、衰减增量、B相对等范数缩放。B-MN只匹配自身轨迹反事实范数，不说两组真实轨迹范数相同。

给出正/零/负完整结论、开发集已见/小样本/严格格式局限/模型副本未绑定revision/整卡遥测缺失。谱变均衡不代替准确率；若不足以判别则明确“不足以判断”，不强行推荐胜者。独立验证或更合理评分仅提出后续方案，不自动执行或新增Gate。中文报告简洁，主结果表、解释边界、真实输出例子及可追踪CSV/JSON即可。

## Agility与交付

最小增量：sealed-gold join、固定统计、诊断汇总、报告。只测身份/选项映射、配对方向、McNemar极端与全同、bootstrap/置换分母等关键路径，核计数与一个独立复算；不重跑C token全审或全套历史测试，不造摘要绑定。最多3窄subagent，不能独立改科学/Git整合/远程写/终态，主executor整合。

普通低风险工程修复在范围内持续；科学/映射缺口报规划。一个合并验收修复轮。CPU工作无需云monitor；若进程长按需后台本地任务管理，不创建周期agent轮询。最终packet含revision/dirty、文件、命令/exit、gold解封时间及映射、3840完整评分、15比较、诊断/报告路径、全部局限和未做动作。送达确认后由规划完成一次阶段综合审计，D不自审整阶段或自行宣布阶段PASS。
