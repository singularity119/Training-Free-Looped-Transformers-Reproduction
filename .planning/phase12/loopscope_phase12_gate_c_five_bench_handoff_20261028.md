# Gate C 新五基准推理授权
Date=2026-10-28
STATE=AUTHORIZED_PREPARE_AND_SUBMIT
EXECUTOR=01a178d6-056c-7992-9675-45cd06c8d6d0
PLANNING=01a1774a-a09f-7100-834a-6aa8a756f91d

用户明确：沿用上轮模型、五组，AIME每题64次，其余四套每题1次；普通题32768、AIME38912；采样按前面对齐的Qwen设置；让原Gate C开始准备提交；quota h20_agi_large_16、8卡H20。本授权覆盖新五bench此前未获推理GO状态，原三bench全部历史合同/产物保持。

按照 [$research-gate-orchestrator](/Users/singularity/.codex/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行，实际读取skill及protocol。repo=/Users/singularity/Desktop/tflt_digai/tflt，branch=loopscope；当前共享HEAD b1d58b549cc03413b92e4be6da058d4375e45584只是交接起点，记录自己提交与B并行变动，保护旧dirty。原C同线程被用户明确复用，无需新线程。

## 冻结科学配置
模型=原C指定OSS副本Qwen/Qwen3-4B-Instruct-2507及同tokenizer，UNVERIFIED_OSS_COPY provenance保持；五组Native/LoopK2/C2/LoopK3/F3，原C相同window、数值、cache、loop参数、BF16、batch1及原生EOS。不得改模型为Base/Thinking或加入thinking标记。精确五组配置从原C已验收配置直接复用并在新manifest列出。

数据=Gate A已验收package_final的AutoLogi2458、AIME30、Zebra grid1000、LCB v5完整167、Super26529；Super必须使用Qwen alignment overlay五例CoT，其他四套base输入。MC3259不进入任务。LCB system_message必须保留，其余按已审nativechat；Super完整packed user不能重复拼fewshot。只允许inference白名单下载，不递归父prefix或读取gold/verifier/private。来源/精确Qwen模板及LCB同集未确认的标记保持。

每组AIME30×64=1920条，其余每题1条；每组32074、五组160370。非AIME一次为用户选定实验设置，不称Qwen官方n=1。AIME指标为correct/1920均值，非pass@64、投票或bestof。模型所有组同题相同预算。max_new_tokens普通32768、AIME38912。

按该Instruct模型使用前面对齐的Qwen non-thinking采样参考：do_sample=true，temperature=0.7，top_p=0.8，top_k=20，presence_penalty=1.5；num_beams=1、repetition_penalty=1.0、use_cache=true。此为用户选定实验配方，不声称精确复现全部Qwen报告设置；Super应用此设置为本实验选择，不冒称报告Base章节给了这些参数。presence_penalty不得用repetition_penalty替代或静默丢弃。先核对可信实现语义；本实验明确只对已生成部分出现过的token每步从logit减1.5（不按出现次数累加、不惩罚prompt-only token），在temperature/topk/topp之前应用，记录为本实验精确实现。使用最小LogitsProcessor及针对性合成测试验证作用域/先后顺序。

planning确定可复现seed策略：按已发布主membership原序给予canonical_index=0..30183，每条seed=20261026+64*canonical_index+rollout_index；非AIME rollout_index=0。五组同题同rollout配对seed，独立模型/随机状态；逐record重设，调度/packing/恢复不得影响seed。AIME64独立seed，不用重复greedy。schedule预先声明identity/cell_id/rollout_id，AIME遵守已发布rollout-ID及0..63。原始文本和token完整保留，新的纯raw入口不携带旧三benchextraction。复用B独立extract→seal协议，C仅盲提取封存不评分，gold留后续评分授权。工程失败与格式失败分开，保持完整分母和missing-only恢复。

## 实施、资源与提交
允许新增followup acquisition旁路、参数化生成/schedule/恢复及最小测试/runbook，复用已验收numerical core及持久化机制，不修改原三bench封存/核心或B评分代码。模型/长输出工程预检与全量推理获准使用灵境quota_project=h20_agi_large_16，总8H20；现场核实96G规格/数量及真实拓扑，不默换141G或增加卡数，不因额度名含16而提交16卡。复用已验证灵境入口/镜像与fresh OSS交付链，允许本Gate单目的local commit和fresh包发布/回读，不需push。不得HPC/SSH、GPU配额外扩容、取消历史任务或操作B CPU任务。

先完成最小合成sampling/seed/role/schedule/续跑测试，和同关键路径长预算资源预检；在已授权8卡范围内选择最小可行预检规格，仍用指定quota，不改投默认池。长输出内存预检须覆盖32768/38912及合理prompt长尾，不以EOS提前结束的短样本证明长形态安全；不使用gold或真实测试outcome调参。先packing1，允许在实测峰值/吞吐支持、至少20%显存余量时使用独立batch1 worker packing2；更高不在本handoff。预检通过后直接提交五套全量，无需重复确认；失败则同science/资源内低风险修复，保留失败证据与fresh路径，不绕过必要检查。返回实际GPUh估计及依据，未知不造ETA；用户尚未给硬walltime预算，不自创科学截断或缩小分母。

输出fresh phase12/gate_c/five_bench_<timestamp>/，报告资产/报告/phase12/gate_c_five_bench_<fresh>/；所有旧输出只读。记录真实提交配置/模型路径/版本/完整sampling、任务ID/链接、环境、EOS/截断/吞吐/峰值/0OM/消耗及闭合逐条回读。B当前评分隔离验证可并行，不阻塞盲推理；B未验收不能发布Auto/LCB有效成绩。新五bench不加入旧三bench12项统计family；当前授权为推理与盲封存，后续评分统计单独handoff。

## 续办与终态
原C独占任务管理与唯一事件式monitor，健康无变化静默。受理先回planning任务ID与状态，禁止把NEW当运行或完成。终态先停monitor，确认executor独立续办；self-send注入同observer turn且不能确认续办时主动发planning AUTOMATION_RELAY_REQUIRED，不静止等待用户。同范围工程失败可保留成功并fresh missing-only修复，不自动Gate BLOCK。最终完整160370身份/输出/token/封存/资源证据回读后GATE_C_FIVE_BENCH_FINAL_AUDIT送planning exact ID并保存确认；材料性科学/资源/隔离权限问题再BLOCK。不得自行PASS/评分/开启下一Gate/归档。

## 用户最新豁免长预算预检（2026-10-28）
planning直接核实原C人类消息01a1819f-1053-7070-8b52-93584a25bf33：“不要预检，直接挂全量8卡，原遇见任务我已经中断”。覆盖上文预检先决条件，PRECHECK=USER_WAIVED_LONG_PREFLIGHT；原task4989995/job4421556仅记USER_REPORTED_STOPPED，不称平台终态已独立确认或预检PASS，不再观察/重提预检。原monitor phase12-h20已工具删除。
允许原C直接提交全160370条、quota h20_agi_large_16总8H20、packing1；模型/五组/采样/seed/预算/输入与盲封存规则保持不变。长预算显存/吞吐未实测明确保留；正式启动核实实际卡型96G/8卡、processor顺序及首批闭合记录回读。不得以本豁免授权默认packing2，不再补开预检或重复询问。后续同范围真实工程故障可按已有missing-only新路径修复授权处理，保护成功记录。

## 用户纠正为标准H20实例并重提（2026-10-28）
planning直接核实C人类消息01a181b8-964f-7af2-a963-a68659a64e1a：“不要用640g，用正常规格，重提，原任务我已经终止”。现实例规格固定H20-8x，禁止H20-8x-640G；quota h20_agi_large_16、总8H20、目标单卡96G、packing1、160370条及所有科学/seed/输出预算不变，USER_WAIVED_LONG_PREFLIGHT继续有效。旧job4421610/task4990049仅记USER_REPORTED_TERMINATED，不称已独立确认平台终态，不再观察或修改旧调度；旧monitor已删除。授权原C使用fresh根重提；旧root只读检查闭合成功raw并按missing-only保留，不覆盖、不把格式失败当工程缺失。新任务受理与真实运行分别报告，不重复确认。

## 用户要求高并发续推包，仅准备（2026-10-29）
planning直接核实C用户消息01a1838a-6eca-7a22-a62b-37ec0d98c309：“并发度太低了，准备一个并发度更高，显存占用更高，速度更快的续推提交包”。允许原C准备标准H20-8x/同quota/8卡、packing2=16独立batch1 worker的fresh续推包及可审阅命令；模型/五组/sampling/pairedseed/32K与38K预算/完整分母不变，旧成功闭合raw全部保留、只推missing。当前job4421649/task4990088继续运行，不授权取消、停止、修改、重提或新增GPU预检；新包只准备，不在旧任务结束后自动提交。
per-process allocator fraction .35及expandable segments是拟议资源配置，需兼容性验证、显式失败记录；旧allocated与reserved证据分开解释。packing2长形态与speedup尚未测，不称已通过或已加速；10秒整卡监控不等于实时硬限额，不自动宣称已有20%真实峰值余量。交付包明确实验性质、内存/吞吐验收及失败时保留成功记录的恢复方式。实际提交仍需用户后续明确授权。

## 用户缩量与旧结果保留（2026-10-29）
planning直接核实C用户01a18390-b31f-7060-9315-9c8d942a2956：AutoLogi取1000、SuperGPQA取1000、AIME每题rollout8；以及01a18392-3071-7613-9ad9-c97f5b12527d确认“全部保留并复用，不重推”。新主面板每组Auto1000+AIME30*8+Zebra1000+LCB167+Super1000=3407，五组17035。两个子集在看正确性/完成状态前按原始候选全集、固定seed20261029独立uniform无放回抽取并物化身份，不能按已完成/长度/正确性挑样；保存明确抽样算法及原序映射。原canonical_index及pairedseed保持，AIME复用rollout0..7，原64倍seed间距不变。
所有已落盘raw完整保留，主面板命中直接复用、只补missing；子集外和AIME8之外旧raw独立封存为额外已采集数据，不进入新主分母、不重推、不删。旧任务停稳后再次扫描所有闭合raw再定missing，不能依赖准备时快照。新结果必须标记用户指定subsample/AIME-n8；AIME每组分母240，非1920，不能再称官方64均值。B已验收评分语义不变，未来评分schedule/完整性检查需显式适配新合同再验收，C不自行修改B或读gold。
当前仍仅准备高并发缩量续推包，不授权停止/修改/重提job4421649或新GPU；旧任务原160370运行状态与新17035准备目标分开报告，避免拿旧总完成数直接除新分母。旧monitor若遇终态，不得按已被修订的160370合同自动重提；保留产物并回报，缩量新任务仍待用户明确提交授权。

## 用户授权提交缩量双worker续推包（2026-10-29）
用户最新明确“允许提交，提交的时候把任务描述写清楚”。C获准发布并提交已准备packing2续推包，标准H20-8x/8卡、quota h20_agi_large_16、17035主面板及全部已冻结科学保持。准备包source445f4777831d1a42bf5ccd2881194ba354181d9c；两套blind子集的精确seed按物化manifest（Auto20261029/Super24261041）记录，后一为独立派生seed；不得重新抽样。先验证旧job4421649终态并两次稳定扫描全部闭合raw，主命中复用、额外完整保留，仅missing新推。不重复提交仍运行任务；本句不额外授权取消旧任务，若仍活跃应先回报具体状态与所需切换动作。
提交时必须在平台实际描述字段清晰写明：LoopScope Phase12五bench缩量续推；模型与五组名称；Auto1000/Super1000/Zebra1000/LCB167/AIME30×8，总17035；旧结果全部保留、主命中复用、仅补missing（填最终核实数）；输出32768/AIME38912与采样0.7/0.8/topk20/presence1.5；标准8H20、指定quota、每卡2独立batch1worker共16；长形态packing2及加速未实测。字段限制时平台写最关键摘要，详细manifest/runbook路径写入描述并保留完整本地文本，不静默丢掉任务目的。受理后直接回读核实描述字段及配置；既有唯一monitor切换至新任务，健康无变化静默，终态按已授权新17035合同保留成功missing-only低风险修复和盲封存，不恢复旧160370目标。

## 用户允许全部fresh重推，packing2任务已受理（2026-10-29）
planning直接核实C人类01a183a2-a022-7c91-8f0f-e437a0149b7f“直接提交，我已经手动停止”、01a183a3-579b-7610-828e-2756eabd4735“重推也可以，快点提交”。覆盖此前提交前逐条恢复旧raw要求，REUSE_POLICY=USER_AUTHORIZED_FRESH_RECOMPUTE；新17035全部fresh，旧full/std结果完整原地保留、不覆盖、不混入新主面板。精确子集、模型/五组/seed/采样/长度均不变。B评分及新subset评分准入边界不变。
C报告旧4421649已独立API STOPPED、旧monitor删除；新job4425263/task4994996受理，初始NEW/fissionnull，source445f4777831d1a42bf5ccd2881194ba354181d9c，标准H20-8x/8卡/指定quota/packing2。bundle=gate_c_bundle_five_bench_r17p2_20261028T175429Z；run=/jindofs_temp/users/557030/tflt/phase12/gate_c/five_bench_r17p2_20261028T175429Z。prior_roots空，archival_prior_roots记录旧根；后续本新实验失败仍保留已成功并missing-only恢复。唯一monitor phase12-worker-h20由C负责，packing2长预算及提速仍未实测。
planning直接读description_readback.json，平台实际任务描述为224字符清楚摘要，完整说明在entry_file同目录task_description.txt及experiment.task_description_full。最初长描述SQL拒绝未创建任务，保留失败证据，不计为有效受理。当前为已受理非完成，C继续实际运行/盲封存验证。

## A100三worker续推包仅准备，等待用户命令（2026-10-29）
planning直接核实C用户01a1853c-6e3e-7162-933c-8b28c3e30c9a：“用80G的A100，每卡3个worker，16卡48并发，已经落盘的全部保留复用，只推缺失的，先准备好，等我命令再提交”。当前H20 job4425263/task4994996继续原配置运行，不取消/修改。仅准备A10080G总16卡、packing3=48独立batch1worker续推包；executor报告quota a100_agi_large_16、历史A100-8x-640G两机各8的拟议配置，尚非受理或实时资源事实。bundle=gate_c_bundle_five_bench_a100p3_20261029T012110Z，source41ea193cc577308f815f076e15950031fa756be8。
精确17035population及模型/五组/seed/sampling/预算不变；仅当前fresh主面板root five_bench_r17p2_20261028T175429Z作为恢复来源，已闭合raw全部保留复用、只补missing，停稳双扫描。更早archive全部保留但不混入主面板。allocator每进程.23合计.69只是拟议PyTorch预算，不含全部CUDA开销，packing3长形态/实际加速未测。
STATE=RUNNING_H20_WITH_A100_CONTINUATION_PREPARED_WAIT_USER_SUBMIT。不上传/提交新包、不新增GPU预检。唯一现有monitor可继续只读观察；任何终态先关闭monitor、保留核验结果并回报，禁止自动重提/repair-submit（覆盖此前自动提交权限），必须等用户后续命令。

## 用户授权A10048续推并已受理（2026-10-29）
planning直接核实C用户01a18544-1f5f-7a13-9502-7c0c7a1744c9：“原H20任务我已经手动停止，直接提交准备好的16卡80G A100、48并发续推包，已落盘的全部保留复用，只推缺失的”，及01a18544-f98e-7fa0-b5ea-2db3968097d9要求简单描述直接提交。本次覆盖prepare-only等待边界；不恢复后续自动重提权限。C报告旧4425263独立确认STOPPED、旧monitor删除。
planning直接读receipt确认新job4426053/task4995839受理NEW/fissionnull；source41ea193cc577308f815f076e15950031fa756be8；bundle=gate_c_bundle_five_bench_a100p3_20261029T012110Z。申请A10080G×16、A100-8x-640G两机、quota a100_agi_large_16、packing3=48；真实硬件及长预算性能尚待运行核实。17035主面板及全部科学不变，prior_roots仅已授权当前17035H20root，启动双扫描闭合records保留复用，仅missing；archive保持。最终复用/missing分母待recovery_ready，不用旧快照冒充。
STATE=A10048_SUBMITTED；原C唯一monitor负责本任务，终态盲核验及回报，不自动评分。后续任何再次提交仍待用户命令，不能自动repair-submit。

## 用户改A100小卡池6卡并快速提交（2026-10-29）
planning直接核实C人类01a18588-c7b1-7c80-a3b0-e57f3b2f8f95要求不传quota_project、小卡池6卡，01a18589-c97f-7ab1-b814-9909759e3741确认80G每卡3worker，01a18589-ec75-7e93-af7c-3c75db98a4dd要求快速提交。此授权覆盖16卡/指定quota，但不授权动态扩容。申请gpu_type=A100、总6卡、6单GPU节点各3独立worker共18；提交完全省略quota_project；实际80G/6卡/拓扑待RUNNING核实。
planning直接读receipt确认job4426207/task4995999受理NEW，fissionnull；source eedccbc，bundle gate_c_bundle_five_bench_a100x6_20261029T024436Z。C报告旧4426053已独立确认STOPPED、旧monitor删除、新唯一monitor启用。prior_roots包含17035H20主根及已停16A100根，已闭合成功全部保留复用、仅missing，archive保留不混主面板。科学/17035/seed/预算不变。STATE=A1006_PACKING3_SUBMITTED；之后再次提交仍等待用户命令，不自动重提或扩容。
