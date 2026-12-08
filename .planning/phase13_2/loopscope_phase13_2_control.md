# 第13-2阶段 control

2026-11-26 用户授权新增 Llama-3.2-3B-Instruct 选窗实验，由原 Gate C 双位置校准轨迹采集线程负责，灵境单任务 8 张 PPU-ZW810E。冻结权重目录为 `oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/frozen_ckpts/meta-llama/Llama-3.2-3B-Instruct/`。交付 P0/Panswer 校准轨迹、曲线及候选窗口分数。

日期：2026-11-16。阶段名 `13-2` 对应目录 `phase13_2/`，不是 Phase15。

```text
PLANNING_THREAD=01a1e477-3590-7042-ae01-13cb36a554ea
REPO=/Users/singularity/Desktop/tflt_digai/tflt
BRANCH=loopscope
BASE_COMMIT=8865d6c92d788ab76cbea030b9fde533c8fea14b
CURRENT_GATE=E
STATE=PHASE_COMPLETE
EXECUTOR=NONE
LAST_EXECUTOR=01a1e770-1fbf-7452-9325-636ddff46680
GATE_A_DECISION=PASS
GATE_B_DECISION=PASS_BOUNDED_PREFLIGHT
GATE_C_DECISION=PASS
GATE_D_DECISION=PASS
GATE_E_DECISION=PASS
AUDITED_COMMIT=2f9b25b55ab6dbb03342ee855b6112c65c86dfe3
FINAL_AUDIT=loopscope_phase13_2_final_audit.md
EXECUTOR_MODEL=gpt-6-astra
EXECUTOR_REASONING=medium
FUTURE_EXECUTOR_MODEL=gpt-6-astra
FUTURE_EXECUTOR_REASONING=medium
CONTINUATION_MANDATE=THROUGH_PHASE13_2_REPORT_AND_CONSOLIDATED_AUDIT
PLAN=loopscope_phase13_2_plan.md
CONTRACT=loopscope_phase13_2_contract_v1.md
HANDOFF=loopscope_phase13_2_gate_e_handoff.md
ACTIVE_SUPPLEMENT=NONE
DEBUG_POLICY=loopscope_phase13_2_debug_reporting_policy.md
ACTIVE_MODEL_TRAINING_JOB_ID=NONE
ACTIVE_TASK_PAGE_ID=NONE
```

用户已在全局统筹线程明确要求制定具体规划、分发独立执行线程，并追加 P0/Panswer 都做。本线程直接核对了来源用户消息。本线程2026-11-16最新用户指令将本阶段执行模型改为 Astra/high，覆盖默认 Sol/high。

2026-11-17用户最新覆盖：“后续执行线程调整为astra medium”“已经创建的不变”。从此后新建executor起使用gpt-6-astra/medium；已创建A/B保持原配置，当前EXECUTOR_REASONING=high准确表示Gate B。不得回改既有线程设置或历史handoff。

## 当前资源授权（2026-11-16用户最新指令）

2026-11-18单窗结果验收：[13,17)/job4504996/page5089437已独立落盘。planning直接读取results_v1及外层REPORT，独立从per_question.csv核验38574唯一pairs，并回算18组总体及四bench共90条汇总C/W/U、分母、准确率一致；seal时间01:08:50 UTC早于gold访问01:08:58 UTC。18组各2143，1811截断留分母，214条匿名agent语义复核有记录（非人类标注）。接受本单窗结果交付，不裁决整Gate E PASS；第一窗[15,19)仍独立由E executor闭合，规划不重提/重算模型。报告入口：../资产/报告/phase13_2/gate_e/w13_17/REPORT.md。总体微平均Native73.215%、LoopK2 73.122%、LoopK3 72.562%，事后最高K3_current_t_lambda0.5为74.428%，仅描述性。D ABSTAIN及跨窗硬件混杂说明保持。

2026-11-17最新用户资源覆盖（直接核验E用户消息01a1e794-4155-7212-93b2-c99f69b60005）：第二窗[13,17)立即提交h20_agi_large_16/16H20，与第一窗[15,19)的a100_agi_large_16/16A100任务并行；总上限16A100+16H20。不等第一窗完成，各窗完成即独立封存评分落盘并回报。第一窗既有任务保留，第二窗H20真实准入后展开，冻结矩阵与backend不变。下方顺序执行/总16卡上限已被此明确授权覆盖。

2026-11-17最新提交方式覆盖：用户要求两个窗口分别为两个独立灵境任务，先提交[15,19)任务。每任务16A100/a100_agi_large_16，逐窗独立落盘；仍由现E executor执行，不新建聊天，不重复已有有效提交。第一窗完成落盘后再第二窗，未授权32卡并发。

2026-11-17用户最新正式授权：两个预指定窗口[15,19)先、[13,17)后，每窗四bench18组，统一native linear+SDPA，a100_agi_large_16/16A100，每窗结果独立完成即落盘。新独立E executor负责必要适配/预检、两波生成及逐窗封存评分；第一窗结果落盘后继续第二窗，不按其成绩修改配方。具体见gate_e_handoff，覆盖下方E未准入状态；D ABSTAIN历史结论保留。

2026-11-17最新D验收PASS，见gate_d_acceptance：四组×两位置main及共同视图共24个combined对象全部ABSTAIN_NO_V3_ELIGIBLE。不存在合并主窗。D执行权关闭、聊天保留；E尚未准入，正式评测不启动。等待双ABSTAIN科学分支：保留本轮弃权结论，或另行冻结探索性单实现/预指定窗口/小矩阵；不自行放宽规则、选最高分或将MMLU局部窗冒称主窗。下方C/D运行授权为历史。

2026-11-17最新验收：C四组采集PASS，见gate_c_acceptance。原始1464条齐全、四组同输入；Panswer351/358/355/356，四组共同345。四任务COMPLETED，长回放及SDPA dispatch证据通过。C执行权关闭、聊天保留；D仅本地既有标量选窗/绘图/比较，四组×双位置，正式路线/矩阵仍待D结果后planning决定；下方C运行授权为历史，不授予新推理任务。

2026-11-17四组扩展：planning直接读取B线程用户消息01a1e5a6-f983-7db1-a31e-d8e12a978c80，核验用户授权现有两路完成后补两路SDPA、其他配置不变。当前C同一executor先完成并保留native/fused × eager，再补native/fused × sdpa；每组366，共1464(group,identity)。每波两路各8A100、a100_agi_large_16，同时最多16卡；不提前停止eager或覆盖输出。C负责四组采集，D独立统一四组选窗比较；不将D执行权交给C。精确范围见ACTIVE_SUPPLEMENT，本条覆盖下方仅两组/732条限制。B仍关闭，B PASS不覆盖SDPA。

最新决定：用户要求两路线选窗都跑，并指定两路各8A100/a100_agi_large_16。B PASS后kernel选择分支已解决为paired C：同366×两policy=732 Native轨迹，各P0/Panswer；anchor已在contract冻结。C可先必要长序列/资源准入再全采集，精确路径/资源/修复权限见新handoff，尚未运行。D后才决定正式测评路线，不自动扩正式矩阵。此条覆盖下方等待统一kernel/不派C历史状态；新executor必须Astra/medium。

C派发回执：create_thread显式gpt-6-astra/medium返回01a1e59a-9e0f-76b0-84c4-5cdba42fac22/host local；set_thread_title确认第13-2阶段-Gate C-LoopScope-Calibration-Acquisition。绑定后启动消息投递返回同一threadId且isError=false；一次即刻snapshot为active。后续按事件等待终态，不轮询或转播debug过程。

最新验收状态：Gate B有限配对预检PASS，见gate_b_acceptance。最终native4503930/5088352与fused4503937/5088359均完成；所有13历史job终态、observer关闭。B执行权撤销，保留聊天。planning直接重算确认跨policy同输入首步不等价，现等待用户选择后续统一kernel；C尚未准入，不创建/派发C。后续还须冻结anchor并补8192资源形态/长replay准入，不能用128-token预检估正式packing。下方debug状态与旧active job字段均为历史，非活动运行身份。

最后资源覆盖：2026-11-17用户要求“两版改为各八卡a100重提”，并确认原任务已终止，planning已直接核验。B native/fused各申请8张A100、a100_agi_large_16，合计16卡；每任务保持单进程实际1GPU/batch1，申请与实际使用分开记录，成本按8卡分配。旧4503851/4503852由executor核验用户终止并ACK；fresh路径/各自deadline，具体执行以ACTIVE_SUPPLEMENT顶部各8卡覆盖为准。下方各4卡/单卡记录为历史，其他阶段默认不变。

最新B资源例外（2026-11-17）：已直接核验用户要求小卡池无卡，paired native/fused各4张A100、quota_project=a100_agi_large_16，总申请8卡。旧4503829/5088251与4503830/5088252为用户手动终止，executor核验关闭旧observer后按fresh路径继续。以ACTIVE_SUPPLEMENT顶部最新覆盖为准；模型/输入/精度/容差不变，不为用满卡扩科学范围，申请与实际使用分别记录。阶段其他任务资源默认不变，仍仅Gate终态回报。

2026-11-17最后覆盖：用户进一步要求fused与原生Torch各一版预检，已直接核验原话。B改为同代码显式kernel-policy配对，两版各单A100默认小卡池/省略quota_project、同模型输入精度容差检查，fresh路径和各自deadline；允许总两卡并发，先兼容检查再提交，最终一起回报Gate。native仅进程内选择fallback，不卸载vendor包。旧fused-only限制被覆盖，其他科学边界不变，详细以ACTIVE_SUPPLEMENT为准。

2026-11-17最新用户runtime修订已在executor线程直接核验：使用镜像自带fused kernels，先做环境/代码兼容检查再单A100重提B；覆盖旧fallback-only guard和先前暂缓。full attention=eager、BF16/TF5.3.0、原模型数据/容差不变。ACTIVE_SUPPLEMENT为精确授权，DEBUG_POLICY继续仅Gate终态回报。历史job字段不代表新作业，最终由executor证据闭合，不跟踪每次debug流水。

2026-11-17最新debug协作覆盖：用户要求执行线程只回报Gate最终结果。DEBUG_POLICY为当前权威，普通debug/失败/修复/受理/监控消息不再逐次送planning；当前B在冻结单A100小卡池及工程边界内可自主进行有诊断与修复依据的fresh retry，不再逐次请示。旧补充的一次retry计数限制由该政策覆盖，其余科学/路径/资源保护仍有效。真正需新决策/权限或不可继续才BLOCK；planning也不转播普通attempt消息。

最新：attempt02/job4503734已FAILED，pip写Jindo依赖目录180秒未返回，模型未开始。planning直读原始日志与最小修复diff，按持续小批量资源授权批准bundle_v3/commit83a472f的一次单A100小卡池attempt03，省略quota_project，依赖改容器/tmp独立目录；详见ACTIVE_SUPPLEMENT。旧job IDs作为失败历史保留，尚无新job ID，等待executor受理事件。B仍未PASS。

最新attempt02已受理：job4503734/任务页5088154，expr_pb_q35_v1_t_20261117001245。规划直接回读submit_a100_03的receipt与submission_base，NEW、A100×1、无quota_project；不把NEW当实际运行。bundle_v2复用、输出fresh attempt02，程序截止2026-11-17 00:37:45上海时间。executor绑定唯一30秒脚本observer，旧4503723失败记录保留，旧observer已退出。当前任务链接https://aispace.alibaba-inc.com/#/train/traintask/detail/5088154；无进一步自动GPU重试。

2026-11-17提交身份登记：Gate B唯一真实GPU attempt已受理，modelTrainingJobId=4503723，任务页5088142，任务名expr_pb_q35_v1_t_20261116235936。规划直接回读gate_b/submit_a100_02的receipt/initial_status/submission_base，确认NEW与A100×1/default、中文model_task_desc；NEW不证明实际分配或运行。程序绝对截止2026-11-17 00:24:36上海时间。此前code_url格式拒绝没有真实job，兼容地址修复属于同一逻辑attempt。executor负责绑定30秒脚本observer与异常/终态/deadline回调，规划不重复轮询；等待其监控确认及后续事件。任务页https://aispace.alibaba-inc.com/#/train/traintask/detail/5088142。

用户明确：“后续预检任务或小批量任务，使用default额度组4卡以内a100，全量任务用a100_agi_large_16，16卡a100”。本阶段作为持续资源授权执行：

- 预检/小批量：默认小卡池，必须省略--quota_project（不传default/空字符串），A100，总申请卡数1–4，按实际工作量选择，不为了用满4卡扩大实验。用户2026-11-17明确此CLI语义，覆盖此前错误的显式default绑定。
- 全量：quota_project=a100_agi_large_16，A100，总申请卡数16；实例形态与分片/packing按实际显存吞吐、平台规格在Gate handoff具体绑定，不能把16误当节点数。
- 规划在上述范围内派发后续已准入Gate，无需逐次重新请求常规卡型/额度/卡数批准；真实预检、科学冻结、精确路径、失败证据和阶段边界仍执行。此授权不自动重开旧Gate或扩大benchmark/模型/配置矩阵，不构成实时库存保证。
- 当前B首attempt已FAILED，用户提供错误139999/projectName:default不匹配资源，并明确省略quota_project才是小卡池；planning据明确根因授权单A100一次fresh attempt02重提，见ACTIVE_SUPPLEMENT。保留失败任务，不机械重试。未来每Gate可在上述资源范围内由planning明确适用的低风险重试政策。

Gate A PASS且执行权关闭；Gate B实际提交权限见ACTIVE_SUPPLEMENT与本节。未授权SSH/HPC。下方中途准备锁定/待用户选择记录均为历史，已由最新明确授权覆盖。

最新覆盖：用户明确“允许，直接提交灵境a100吧default额度组”。Gate B现授权单A100/default一次真实预检及必要包上传/隔离输出，bundle_v2、提交+25min程序deadline、无自动GPU重试；平台镜像/额度/释放时限未知允许本次受理与运行验证，精确范围以ACTIVE_SUPPLEMENT为准。旧准备-only及H20请求为历史，不再阻塞这次提交。无C/正式评测权限。

Gate B派发回执：create_thread显式gpt-6-astra/high返回01a1e4b7-f632-7b43-b2cc-28c747a3884f/host local；set_thread_title确认第13-2阶段-Gate B-LoopScope-Dual-Probe-Preflight；绑定后启动消息send_message_to_thread返回同一ID/isError=false。当前等待B_RESOURCE_READY或材料事件，规划不轮询。A关闭通知已送达原executor。

收到B_RESOURCE_READY（commit5646cd67f8bf9b91d97c0f58bd11a40ac85557a2），非终态。资源提案单H20/两attempt总≤1GPU-hour尚未授权；任务级分配截止与实际安装/停止入口需补全，官方镜像/余量/价格未核实。详见gate_b_resource_review。B继续准备，GPU/上传/任务控制仍锁定，待完整具体方案后由用户决定新资源授权。

最新B_RESOURCE_READY_UPDATED：commit b8b783f65aed23936bf1de8ffe26a7083a9a8705、bundle_v2。安装已纳入提交+25分钟的绝对程序deadline；平台初始化/释放、expireMinutes效力与停止接口仍未核实，撤回此前<0.5/≤1GPU-hour硬上限提案。已向用户提出具体选择：单H20/仅1attempt/无自动重试，接受平台占用成本不确定性且具备任务页人工停止兜底；或保持未提交先解决停止能力。回答前资源/上传权限仍锁定，不以等待时间当批准。此为等待新资源授权，不是Gate B终态BLOCK；证据见gate_b/B_RESOURCE_READY_UPDATED.md。

当前工作区已有 README、phase11 control、AGENTS、PROJECT_MEMORY 修改及大量历史未跟踪资产，全部保留；不合并提交、不清理、不覆盖。新阶段仅使用专属路径。旧 Phase13/14 保持独立授权。

Gate A创建回执：threadId=01a1e47f-16f5-7263-a2f2-6ddd5335028b，hostId=local；set_thread_title返回完整canonical title。create_thread显式high校验报错后，仅创建Astra只读待绑定线程；随后send_message_to_thread显式model=gpt-6-astra、thinking=high设置成功，未以低档执行代替。

正式handoff投递已确认：send_message_to_thread启动消息显式Astra/high，返回同一threadId且isError=false。完整包为本目录gate_a_handoff，control/contract/plan一并指向；执行权仅A。规划后续等待终态事件，不做常规轮询。

Gate A出口：校准与正式成员隔离、真实架构/环境版本证据、混合缓存事务及双位置采集最小实现和针对性CPU测试；规划验收通过后派发 Gate B。A不声称真实权重/GPU验证通过。完成的执行聊天保留，不归档。

2026-11-16 Gate A非终态EOS决策：规划直接核验tokenizer added_tokens、eos/pad声明及assistant模板结束标记，接受单EOS248046、pad248044；权威定义已补入contract_v1。A继续原范围CPU实现，B仍锁定。此为生成前配置绑定，不修改源config，不开放真实推理。

2026-11-16用户LogiQA科学修订：先明确保留正式256、校准排除6道同题；继而要求dev按比例抽256。最新权威合同为contract_v1：dev1569→排除6→候选1563→等概率无放回256，独立PCG64 seed20261116；P0/Panswer共用，不按答案筛选。官方test原始1572条已从固定revision的历史inference包直接计数核对。其余校准规模不变，预计合计366。A按修订继续构建并核验manifest，保留原冲突证据；未因此验收A或开放GPU。

终态路由：executor向本线程发送唯一 GATE_A_FINAL_AUDIT 或真正 BLOCK，并保留投递成功响应；无法确认时输出 TERMINAL_DELIVERY_UNCONFIRMED。长任务采用脚本监控，仅异常/完成唤醒绑定executor，规划不轮询。后续GPU Gate须读取 script-task-monitor 技能并固定精确路由。
