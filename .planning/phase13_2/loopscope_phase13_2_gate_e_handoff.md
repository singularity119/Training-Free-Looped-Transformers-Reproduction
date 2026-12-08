# Gate E：两窗口四bench十八组推理测评

最新覆盖（2026-11-17）：planning直接读取E线程用户消息01a1e794-4155-7212-93b2-c99f69b60005，用户明确“第二窗任务也提交吧，h20_agi_large_16，16卡h20”。授权立即提交[13,17)独立16H20任务，与第一窗[15,19)独立16A100并行；第二窗quota_project=h20_agi_large_16，第一窗仍a100_agi_large_16。本次总并发上限为16A100+16H20，覆盖下方必须等第一窗落盘及总<=16卡条款。已受理第一窗保留，不重复提交。两窗各完成即独立回读、预测封存、评分、报告落盘及WINDOW_RESULT_READY，不等待另一窗。18组、成员、native linear+SDPA、BF16及评分冻结不变。H20必须在自身任务内完成相同关键路径真实短检查和长资源准入再展开正式worker，不能拿A100显存/算子证据替代；如需不同软件依赖或算法配置则先报告科学影响。记录实际GPU型号、SDPA算子与环境差异，跨窗口比较披露硬件混杂，不能直接归因于窗口位置或比较墙时推断速度。其他低风险修复、独立输出及监控约束不变。

2026-11-17用户最新提交方式：两个窗口必须拆成两个独立灵境任务，先提交[15,19)，再提交[13,17)；不把两窗串在同一个平台任务内。仍由本E线程负责，每任务独立名称、job ID、manifest、deadline、输出与结果报告，每个正式任务16A100/a100_agi_large_16。沿既定顺序在第一窗完成并落盘后运行第二窗，同时申请不超16卡；用户本条没有要求两任务并发。若已受理第一窗独立任务则保留，不重复提交；若已有与该要求不符的任务，仅先核验实际状态并报告具体差异，不盲目取消重提。

PHASE=13-2；GATE=E；EXECUTOR=01a1e770-1fbf-7452-9325-636ddff46680；PLANNING_THREAD=01a1e477-3590-7042-ae01-13cb36a554ea；MODEL=gpt-6-astra；THINKING=medium。

按照 [$research-gate-orchestrator](/Users/singularity/.agents/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行，实际读skill及references/protocol.md、AGENTS、control、contract_v1、B/C/D acceptance。云提交读quake-train，监控读script-task-monitor。用户明确创建新执行线程、两个窗口四bench18组推理测评、先[15,19)、a100_agi_large_16/16A100，随后明确native linear+SDPA以及每窗口完成即独立落盘。本handoff明确授权E包括逐窗口生成、封存、评分和结果落盘，覆盖原E只生成/F单独评分的旧职责划分；不得等待第二窗完成才交付第一窗结果。

## 冻结实验

repo=/Users/singularity/Desktop/tflt_digai/tflt，branch=loopscope，base=873dd416fdb9c61ef431132e09b7934e436b2448。用户预指定窗口第一波0-based [15,19)（inclusive15:18），第二波[13,17)（inclusive13:16）；各宽4，入口出口B15/B19及B13/B17。保留D ABSTAIN为历史结论，不称本轮窗口由selector选出。两个窗口、18组和参数在首次outcome前同时冻结，不依据第一窗成绩改第二窗。

正式统一native_torch linear + SDPA full attention；沿C native_sdpa实际通过镜像reg.docker.alibaba-inc.com/algorithm/quake:torch-2.10-cuda128-cudnn9-rocky9-train-v2.0、Torch2.10.0+cu128、TF5.3.0、BF16、独立batch1。模型只读原OSS Qwen3.5-4B，thinking=false、原CoT正文、新tokenizer渲染、greedy/max_new_tokens8192、EOS248046/pad248044、无MTP/量化。不得扩大为四后端矩阵。

题集只用A已闭合formal2143：MMLU-Pro1203/GPQA428/LogiQA256/BBH四任务各64共256；从gate_a/data/membership_v2_logiqa256正式manifest定位，保留身份/顺序/选项/原提示。校准366不混入。每窗口18×2143=38574，两个窗口上界77148条；每窗包含完整Native结果，不能静默省掉一组或重用历史Qwen模型预测。

18组精确复用历史manifest：Native、LoopK2、C2、A、B、B-MN、K2_fixed_t0_lambda0.1、K2_fixed_t0_lambda0.5、K2_fixed_t0_lambda0.9、K2_current_t_lambda0.1、K2_current_t_lambda0.9、LoopK3、K3_fixed_t0_lambda0.1、K3_fixed_t0_lambda0.5、F3、K3_current_t_lambda0.1、K3_current_t_lambda0.5、K3_current_t_lambda0.9。C2=K2 current_t .5，F3=K3 fixed_t0 .9。权威旧配置入口.planning/phase13/mmlupro10_20261110/formal1_20261110024825/package/{plan_manifest,runtime_config}.json及.planning/phase13/logiqa_bbh18_20261110/HANDOFF.md，逐项映射K/h/lambda/gamma/方向/干预行/归一化，保存新manifest；不能仅按名字猜参数或改A/B定义。

fixed_t0保留t=0拟合不衰减、后续复用，decode零重新拟合；current_t/A/B/B-MN沿原定义。谱目标行为旧prefill最后有效非特殊行与decode当前行，不混同P0探针位置；不扩全prompt干预。主要比较为谱方法对同K Loop、Loop对Native，fixed_t0为主要分析族；四bench各自固定分母，BBH四任务等权。不得以最佳配置倒推窗口/后端。

## 最小充分工程准入与执行

复用phase13_2独立adapter与C成功launcher，新增专属谱干预适配，旧wrapper/cache/策略/历史实验只读。B只验证原生/K1/K2有限路径，C只验证native采集：不能冒称18组K3及谱方法已GPU验证。先针对性CPU验证混合KV/conv/recurrent完整回滚、stash一次、K1恒等和谱schedule，继而同后端真实短预检覆盖两个窗口相位、K2/K3、各独特谱路径和题间清理；首题长资源准入，真实测量决定workers/packing。不重复无关整套测试。

全量每波quota_project=a100_agi_large_16，总16A100，两个窗口顺序执行，同时申请不超16。常规独立小预检按默认小卡池<=4A100且省略quota_project；可将必要准入阶段放在已授权16卡任务中，通过才展开正式workers。无自动扩大卡数或四路线。实现不同配置隔离状态，不共享模型内可变谱状态。沿C /tmp依赖，云入口保持已验证阿里hxt-tflt兼容地址；允许上传本阶段精确运行包、无gold输入及独立输出，禁止push/SSH/HPC/覆盖旧结果。

输出根使用/jindofs_temp/users/557030/tflt/phase13_2/gate_e/w15_19/<fresh_attempt>/与w13_17/<fresh_attempt>/，对应既有OSS映射；新包在用户既有/jindofs_temp/users/557030/tflt/下p132e独立版本目录。提交中文说明包含模型、窗口、4bench18组、条数及输出目的；独立task名/manifest/deadline。deadline以预检实际吞吐和剩余成员估计，不复用25分钟预检截止。保留失败证据，允许有根因修复的fresh重试，只补缺失/基础设施无效pairs；截断和解析失败不是重推理由。受理不明先查重，不机械重试。

## 每窗落盘与评分

两窗结果分别存.planning/phase13_2/gate_e/w15_19/及w13_17/；人类报告分别存/Users/singularity/Desktop/tflt_digai/资产/报告/phase13_2/gate_e/w15_19/及w13_17/。每个完成样本即持续写入；每窗38574唯一pairs闭合后，立即回读原始输出、保存gold-free预测并封存，然后关联gold评分，落盘该窗REPORT.md、总体/每bench/BBH子任务/逐题结果表、配置manifest、覆盖/截断/C-W-U、基线差值和job资源证据。完成第一窗上述交付后才进入第二窗；不得只在内存累积或等两窗全部完成才保存第一窗。无需新增人工放行，第一窗结果不改变第二窗冻结配置。

主parser在生成前冻结为Phase13最新已定口径：GPQA/MMLU-Pro严格B（仅去尾空白后精确末行Final answer: (X)，各自合法选项集，无语义回退）；LogiQA/BBH语义最终选择v1，复用历史已有实现并针对题型验证，禁止按本次成绩改parser。主生成预算全部8192，不套用旧MMLU2048截断表。解析失败U保留分母，基础设施缺失单列；C anchor不是评分parser。生成/提取阶段不读gold，预测封存后仅对应正式成员gold关联。允许当前新预测评分，不重算全部旧模型历史输出。

本E交付描述性18组比较及逐题变化；不新增未经冻结的显著性family，不以事后最优配置作确认性结论。评分前将具体parser源码/版本、精确参数和读取字段写入manifest，不再向用户重复请求已授权普通实现/评分操作。

## 边界与回报

保留旧dirty，仅提交本阶段专属新代码及针对性测试，文本编辑用apply_patch。至多3有界工程子agent，scheduler/Git整合/终态仍由executor唯一负责。每波唯一脚本observer，终态主动唤醒本executor，监控不是继续执行的owner。普通debug静默；第一窗落盘后向planning发送一次WINDOW_RESULT_READY（路径、覆盖、状态），这是用户要求的阶段结果，不是Gate终态，不等待ACK就继续第二窗。两窗完成发唯一GATE_E_FINAL_AUDIT回planning并保留成功投递，若真正科学/权限阻塞则最小BLOCK；不自行PASS。
