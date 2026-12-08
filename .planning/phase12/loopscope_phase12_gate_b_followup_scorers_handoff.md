# Gate B 五基准评分器接入与验证
Date=2026-10-27
STATE=AUTHORIZED_EXECUTION_GO
EXECUTOR=01a1776a-bde8-7bb3-b04d-fbab73fb132e
PLANNING_THREAD=01a1774a-a09f-7100-834a-6aa8a756f91d

用户明确指定原Gate B继续接好五新bench评分器并验证，AIME整数精确匹配；SuperGPQA明确最终答案主口径、作者解析器对照；先不启动正式推理。本文件覆盖旧B关闭状态仅限该支线，旧B GPU豁免/排队任务不得恢复或操作。ACTIVE分支与原三基准Gate D独立，D正在执行的评分/数据/core不能改。

实际读research-gate-orchestrator SKILL及protocol、AGENTS、最新control、本handoff、gate_a_followup_contract_proposal、三套详细准备证据、gate_a_followup_acceptance、gate_a_qwen_alignment_acceptance及configs/loopscope/phase12_qwen_alignment_proposal.json。现场核对repo /Users/singularity/Desktop/tflt_digai/tflt、branch loopscope、HEAD/dirty；保护其他executor提交及旧dirty。用户指定复用该原线程，保持可见不归档。

数据主包：资产/数据/phase12/gate_a_followup_20261027T045509Z/package_final；新prompt overlay：gate_a_qwen_alignment_20261027T065936Z/package。主30184，Auto英1575中883；AIME30；Zebra grid1000；LCB167；Super26529。Zebra MC3259辅助不纳入主范围，不必扩展评分。五套不并入D三bench family。不得生成模型预测或读取D/E模型结果调解析规则。

必须实现：统一可消费CPU评分入口，以identity+future cell+rollout连接、逐条结果/错误原因/汇总，数据渲染和gold读取隔离。无需造通用评测框架。保留源模型原文和独立提取决定；先盲提取封存再gold的正式运行接口可用合成数据端到端验证，不用真实测试标签造模型输出。

1 AutoLogi：复用作者输入检查与全部constraint_list，接受任意合法解而非固定字符串EM。沿作者安全literal提取协议；原生verifier及生成候选只可在隔离CPU环境执行。核实作者字段/调用链、最小合成合法多解/违约/格式失败/超时，必要代表性作者示例，不对所有真实测试求解。
2 AIME：用户已选纯整数exact match，不用MathVerify+LLM cascade。沿A准备final boxed或明确最终Answer提取单个0..999整数，前导零等价；拒绝无最终承诺、互相冲突、分数/小数/越界等，完整规定格式边界后用合成case冻结。每次生成二值评分，30*64均值契约=1920完整分母/未来组，非pass@64/投票；目前只有计划无预测，未知seed/mode不自动补。
3 Zebra：固定作者last-complete JSON/按House和列对应/lower strip及原生list-cell逻辑；full-grid准确率主、cell辅助。合成全对/部分错/缺格/坏JSON验证，不用gold挑best-of-n。
4 LCB：接固定作者代码提取、public+private测试执行、全部case通过才pass的评分；stdin/functional均验证。允许在真正隔离环境中解码原private payload、核完整case/schema，不在宿主pickle或运行未知代码。固定镜像/精确Python及依赖、作者timeout和实际CPU内存限制，核错误码/runner错误。不得将reliability_guard或普通subprocess冒称sandbox。
5 SuperGPQA：主口径明确最终答案，适配每题4–10选项；合法明确标签或唯一选项文本映射，大小写/常见boxed/Answer格式可识别；不扫描推理里任意字母，不解题，不在冲突时猜。作者固定原解析器（最后行后全文label/text fallback）作为同输出对照，保持原语义并如实记录原每regex timeout/外层资源截止；不静默改成主规则。先两套盲提取、分别封存再gold，分别输出主/对照及差异原因。仅合成样例验证，禁看新正式outcome选规则。5-shot CoT提示保持A overlay，不因scorer接入变更。

隔离执行权限：允许本机已有容器/等效真正隔离CPU runtime中的合成执行、作者程序验证与private payload解码；可建立项目专属venv/镜像、安装最小依赖，不改全局系统配置。不使用HPC/SSH/VPN/browser，不提交任何GPU/云调度，不操作B/C/D14历史任务。隔离应无网络/无凭据/只读runtime及单题输入、有限临时写入/CPU内存/pids/wall time。若本机无可用隔离runtime，先完成非执行评分器和静态接入，报告最小环境缺口及具体可执行方案给planning，不把宿主直接执行当替代，不为此自行购买或提交云资源。

最低充分验证：各任务有意义的正负/解析冲突/超时/异常合成测试；两类代码题隔离真实执行；全数据schema/identity/答案域和评分资产可加载，标签只用于搬运核对，不进入推理视图或合成预测。区分模型答错/格式失败与环境故障，工程缺失不静默计为有效完成，不删分母。完成后冻结规则版本/精确环境/可复制命令/退出码、可消费runbook。无需重审A全部OSS或重跑全仓测试，证据足够即交付。

新增D不冲突的src/tflt/loopscope/phase12_followup_scoring*、scripts/loopscope/phase12_followup_score*、tests/test_phase12_followup_scor*或等效B专属路径，不要改原phase12_scoring/core/现有D与旧A产物；必要跨路径改动先说明最小原因。产物资产/报告/phase12/gate_b_followup_scorers_<fresh>/；机器证据.planning/phase12/gate_b_followup_scorers_*。允许本Gate明确文件单目的本地commit不push，规划control/handoff/plan只读。若发布消费包只用已授权phase12/data全新B prefix并直接回读，不覆盖旧包。禁止摘要值。

最多3有界子agent分拆评分器/隔离检查，executor独占整合和终态；不得跨Gate/再委派。仅本Gate同范围低风险工程修复。最终GATE_B_FOLLOWUP_SCORERS_FINAL_AUDIT或材料性BLOCK，主动送planning exact ID并保留确认（用户已授权Gate协作），不得自行PASS/启动正式推理/归档。报告明确已真实执行验证与未闭合项，不以静态检查称隔离评分通过。

## 2026-10-28用户决定：两套执行验证延后至灵境CPU
用户明确不安装本机Docker；AutoLogi与LiveCodeBench的真实隔离执行验证延后至后续推理测完后，在灵境CPU完成。覆盖此前本地runtime安装待确认方案。当前已接入代码及29项CPU测试保留；两套真实执行和LCB167私有测试解码/schema仍为DEFERRED_UNVERIFIED，不称PASS。
本轮B准备责任以IMPLEMENTATION_ACCEPTED_EXECUTION_VALIDATION_DEFERRED收尾，聊天可见；禁止本地容器安装、不为验证自行提交灵境任务。用户指定了后续验证平台与时序，不等于现在启动正式推理或资源调度；当前正式推理未授权状态保持。后续推理完成后，灵境CPU先用合成正负/超时案例验证真实评分路径及private schema，再对模型输出正式评分；不得在验证前把两套成绩当有效结果。后续CPU部署需明确资源/镜像/隔离执行边界，不能将普通CPU进程自动视为已验证sandbox。

## 2026-10-28最新授权：由原Gate B现在提交灵境CPU验证
用户在planning明确说“允许提交灵境cpu”，随后指定“让gate b做”。该最新授权覆盖上一节等待后续推理完成及禁止云CPU提交的限制；原executor 01a1776a-bde8-7bb3-b04d-fbab73fb132e 现在继续执行本支线。STATE=AUTHORIZED_LINGJING_CPU_EXECUTION_GO。

按照 [$research-gate-orchestrator](/Users/singularity/.codex/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行，并实际读取skill及references/protocol.md。先核对已有灵境身份/需求/入口/镜像及当前CPU规格权限，选最小足够的单节点CPU资源；不使用GPU。允许准备和上传fresh本Gate代码/数据消费包、最小项目依赖及镜像、提交灵境CPU环境探针和验证任务，并在同范围保留失败证据后低风险修复重试；不得重复提交结果不明的任务。复用已有提交与OSS交付链，记录资源配置、代码版本、实际runtime、任务ID/URL、日志及独立输出回读，不把受理/排队/平台FINISHED称为验收通过。

先验证实际隔离能力，之后才在隔离内执行AutoLogi verifier/LCB代码或解码private pickle。沿docs/loopscope_phase12_followup_scorers.md冻结语义、Python/依赖、单题CPU/内存/pids/wall限制；若平台需要替换Docker适配层，可在本Gate旁路实现等效隔离并实测禁网、无凭据、最小只读挂载、有限临时写入、非root和超时清理。普通subprocess或仅平台外层容器不能自动算通过。不得安装本机Docker或改全局系统配置。

验收仅包括两套合成正负/格式/异常/超时真实执行、LCB stdin及functional路径和167条private payload完整case/schema审核；不生成新模型预测、不启动正式推理、不用真实gold伪造预测、不改评分科学规则。保护所有历史B/C/D/D14任务和产物，其他Gate状态保持。新输出使用本Gatefresh目录，OSS限定已授权phase12前缀下fresh B子路径。无需重做已验收的全数据准备或全仓测试。

提交后报告任务回执及一次真实状态；若需等待，由原executor依协议持有唯一事件式monitor，健康无变化保持安静，终态回到原executor继续回读和验证，planning不重复监控。最终将GATE_B_FOLLOWUP_SCORERS_FINAL_AUDIT或材料性BLOCK发回planning 01a1774a-a09f-7100-834a-6aa8a756f91d并保存送达确认；保持聊天可见，不自行PASS或进入下一Gate。
