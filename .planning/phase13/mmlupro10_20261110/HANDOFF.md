# Gate I：MMLU-Pro按域10%十八配置推理与评分
COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR
PLANNING=01a19b71-a6dc-7bb1-aaba-c3e385861a4c
EXECUTOR=01a1c16f-eb6b-7c53-80a6-afa475e7ba74
TITLE=第13阶段-Gate I-LoopScope-MMLUPro10%十八组
MODEL=gpt-6-astra
THINKING=low

用户2026-11-10明确要求新执行线程、astra low、灵境a100_agi_large_32、总16张A100、从MMLU-Pro各域等比例抽10%并按本阶段配置推理评分；随后确认全部18组/同一Instruct模型、5-shot CoT greedy8192、最终选择v1主评分+S2辅助、种子20261110每域10%四舍五入无放回所有配置同题。授权准备、必要预检、提交、监控、完整回读与评分，无需再问是否提交；科学或资源材料性不确定由规划问用户。
按照 [$research-gate-orchestrator](/Users/singularity/.codex/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行，实际读取skill和references/protocol.md、quake-train、script-task-monitor及tflt/AGENTS.md。不要接管正在进行的Gate H GPQA统一评分。

## 冻结科学
模型Qwen3-4B-Instruct-2507，沿Phase13成功formal4所用OSS副本，明确UNVERIFIED_OSS_COPY，不冒称字节等于HF revision。不下载模型到Mac，不换模型。
18组直接读 .planning/phase13/gpqa_retest_20261104/plan_manifest.json及资产/报告/phase13/gpqa_retest_plan_20261104/PLAN.md：Native、LoopK2、C2、A、B、B-MN、K2 fixed-t0 λ=.1/.5/.9、K2 current-t λ=.1/.9（.5即C2）、LoopK3、K3 fixed-t0 λ=.1/.5/.9（.9即F3）、K3 current-t λ=.1/.5/.9。无lag1，无配置挑选。窗口15–18原实际语义、K2 h=.5/K3 h=1/3、cache first/decode full、原谱银行拟合/复用、A/B/BMN定义均保持。每条独立batch1。
TIGER-Lab/MMLU-Pro test revision b189ec765aa7ed75c8acfea42df31fdae71f97be，预期12032题/14域。沿D7实际原选项顺序和每域5个validation CoT示例/顺序、原生chat模板。test不读答案来抽样；validation示例答案是合法few-shot输入，与test gold隔离。源可只读固定HF revision/国内镜像及已有OSS，不访问HPC/SSH/VPN。若旧fewshot不能精确重建，报告具体缺口，不静默换样例。
抽样：category名字排序，各域成员按原canonical source row排序，用单个numpy Generator(PCG64(20261110))按域顺序无放回choice，n_domain=floor(N_domain*0.10+0.5)，避免Python银行家round；选中后按原source顺序排序。冻结14域原N/抽样n、全部identity与实际选项，各配置共享同一面板；总N以实际计数为准，不能硬称1203。不按旧正确性、长度或输出筛题，不去原生重复。
生成5-shot CoT、greedy/do_sample=False、8192 max_new_tokens、BF16、无量化；generation有效参数与EOS/pad/模板显式记录。沿formal4 Torch2.3.1+cu121/Transformers4.51.3成功环境为起点，核对官方A100镜像及实际兼容性，不自动切版本。

## 工程资源与权限
唯一quota a100_agi_large_32，总16 A100；核验官方实例、总卡/节点语义及权限，预计双8卡节点需真实全局rank唯一分片。读formal4包/启动器/receipt与失败修复：.planning/phase13/gpqa_retest_20261104/full/20261104T094719Z_r3/。保留节点本地源码 staging、禁共享pyc、物理LF JSONL解析。不要把8卡入口直接改数字即宣称16卡验证。
允许新路径数据/代码包OSS上传、灵境最小有效预检和正式推理、同科学低风险工程修复/仅缺失无效续跑。预检用synthetic或可保留正式样本，同模型/5shot/关键算子/双节点分片路径，合理控制<30min；不需要HPC debug分区。packing由新5shot实际显存/吞吐选择，不能直接继承GPQA每卡6进程，保持batch1及余量。正式后每组逐条落盘、独立group索引、完整题集/coverage/环境/截断/实际生成回读。
最小CPU实现与验证充分即推进提交，提交前只保留错误入口、资源、数据/配置与重复任务必要检查。用户未豁免预检；若准备出现科学或配额不确定及时向规划报告。平台描述写清MMLU-Pro按域10%、Instruct2507、18配置、推理输出与评分，实际CLI参数核对不猜。
不改protected runtime或他人dirty；无Git push/远端仓库写权限，无取消他人任务、扩大16卡、改quota/模型/数据/prompt/预算。代码增量放phase13独立模块/入口。新证据 .planning/phase13/mmlupro10_20261110/<fresh>/；产物 资产/报告/phase13/mmlupro10_20261110/；云根用同主题fresh目录，不覆盖历史。
唯一脚本monitor600秒，正常静默，不用agent循环心跳；异常/终态唤醒本exact executor，确认投递/停止/锁释放。取得真task/job立即回报规划：NEW/容器/加载/生成/覆盖各证据分开。无重复提交探测连接；超时先查是否已创建。

## 评分授权与产物
本Gate包含推理和离线评分，不必新开评分Gate。全部18组完整覆盖与实际选项/身份核对闭合后，按资产/报告/phase13/明确最终选择与统计口径_v1.md提取；按每题实际合法选项范围，不硬编码A-D，模糊文本/冲突/撤回/未完推理保留U。盲复核视图遮test gold/配置/旧分数，先封存预测后test gold join。旧S2-MMLU-Pro为辅助对照，不与主评分混合，不对比GPQA分数。
最多3个有界子任务做当前Gate工程或匿名复核，无嵌套/独立提交/终态权限。历史见过汇总需披露，抽样不是全新未见确认集。
主表18配置N/C/W/U、ACC=C/N、未决上下界、deltaNative和同K Loop、同题gain/loss；各14域同样列n/ACC/delta，macro辅助、micro为主，不新增显著性family。所有失败未决保留分母，基础设施缺失必须补齐或标完整评分未完成，不能当0凑齐。提供CSV/中文报告、逐题结果/封存预测/配置与域抽样表、S2独立附表、截断/token/成本。与历史D7仅标全量/子集及平台/规则差异，不称直接同题提升。
终态GATE_I_FINAL_AUDIT回规划并确认可见送达；普通工程问题先报规划，材料性不确定规划问用户。无法投递写TERMINAL_DELIVERY_UNCONFIRMED。执行不自判PASS，不开下一Gate。规划轻量核验覆盖/identity/计分复算，保持用户明确授权内持续完成。
