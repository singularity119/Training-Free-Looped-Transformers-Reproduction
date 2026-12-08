# Gate D-9-B — 灵境Thinking复现

2026-10-21最高优先级用户直接全量修订：planning已读取本executor用户原文“取消这个环节，直接做全量实验，快速推进”。停止exact来源CPU task4953480/model4391356，取消HF逐字节比对要求；使用指定OSS Qwen3-4B为本次模型基准，原HF revision仅历史目标，未核实事实必须显式记录。授权立即fresh H20-8x-640G×16、h20_agi_large_16正式三组1344，不要求补独立预检/容量前置。修改admission/worker最小opt-in以表达user direct full waiver，不填preflight_passed=true或虚构capacity/source evidence；持久化model_revision可用null/UNVERIFIED配合实际OSS来源，不能硬编码旧revision并宣称实证。保留旧科学参数、原448、seed、pool/gold屏障与统计；三组同OSS副本，报告不能称与旧HPC精确权重同版本的已证复现。无新增科学臂。实际启动健康日志/版本/整卡显存仍采集，packing1；失败仍证据保留并低风险fresh恢复。所有下文来源/预检硬门仅作历史，由本条覆盖，不得为此再等待用户批准。确认CPU停止再维护单一正式monitor，不碰其他任务。

2026-10-21操作补充（来源传输超时）：授权同executor用最多一个并发灵境CPU-32、墙钟≤3600秒、0GPU做固定模型来源网络/Jindo诊断及直接字节比较；核实合法CPU资源/额度，不猜用GPU quota。来源仍仅原Qwen3-4B固定revision与指定OSS，fresh tflt staging，模型云端临时文件可用，不下载Mac/覆盖源。增加连接/首字节/读取吞吐阶段日志，不打印凭据或模型内容；先定位900秒超时原因，再按证据同科学fresh重试，不仅调大timeout。CPU结果不代替CUDA预检；来源核清后继续用户授权640G16H20预检→全量。若CPU部署权限不具备，继续安全本地诊断并报告最小缺口，不转投其他未经许可平台。唯一monitor跟随真实任务，CPU按短任务smoke10min或probe30min，失败旧GPU不继续轮询。

2026-10-21最新规格覆盖：用户在本executor直接要求“h20_agi_large_16 不要用960g”，planning已读取原消息确认。使用H20-8x-640G、总16H20、quota=h20_agi_large_16；允许核对并停止本Gate960G预检task4953407/model4391283/git21146825后fresh重提，保留原尝试与终态证据、确认不双跑，不影响其他任务。覆盖下文默认960G及不取消本Gate旧规格的限制；科学、预检准入与唯一monitor不变。

2026-10-21最新用户资源修订：quota_project=h20_agi_large_16，总16张H20，覆盖下文h20_agi_large/8卡限制。科学三组1344不变，packing1/batch1不变；按实际合法H20-8x规格双节点8+8并核验真实rank/各节点leader/共享pool就绪及16worker分片并集，不能只改train_node_num。先核对自有job，未提交直接切换；已有任务保留并报告，不盲取消/双提交。有效同路径预检可复用，新增双节点路由须最小真实验证；通过后直接全量。唯一monitor跟随exact新job集合，不能重叠建监控。若已有旧8卡正式采集在途，先回planning给exact状态和最小无重复转换方案。

COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR
EXECUTOR_THREAD=01a15ddb-5ea0-7112-8468-62b463c996b5
EXECUTOR_MODEL=gpt-6.1-sol
EXECUTOR_REASONING=high

创建时按用户临时许可省略模型/档位；随后用户要求重试规定组合，send_message_to_thread显式model=gpt-6.1-sol/thinking=high返回成功，绑定和GO在该设置请求被接受之后生效。此前创建失败未产生重复executor。
EXECUTOR_HOST=local
CANONICAL_TITLE=Gate D-9-B-第11阶段-LoopScope-灵境Thinking复现
PLANNING_THREAD=01a15d9c-ee8b-7502-97b2-a40f732e00f5
PLANNING_HOST=local

按照 [$research-gate-orchestrator](/Users/singularity/.agents/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行，实际读取skill和references/protocol.md；同时读lingjing-h20-eval与quake-train。用户已明确授权数据放OSS、代码修好后用h20_agi_large的8卡先预检，通过直接全量，不重复问提交许可。只在exact绑定及GO后执行。本Gate独立于已PASS关闭D9A和历史D7/D8。问题/操作权限向planning报告，唯一GATE_D9B_FINAL_AUDIT或真正BLOCK必须可见投递确认，否则TERMINAL_DELIVERY_UNCONFIRMED。用户协议授权本Gate向planning消息及唯一monitor self-wake。最多三并行subagent限窄工程/只读检查，不得独立调度、Git整合、终态或跨Gate。

## 起点、目标和科学

repo=/Users/singularity/Desktop/tflt；branch=loopscope；HEAD=e46cc2e50a5e83abcf7a9f98b693d2494528dee9；已验收runtime source=23aebc2ab3288d0dc126990687083d41489845a5。先记录status/branch/HEAD/toplevel/基点祖先，保护planning现有dirty。允许继承最新授权planning文件并随本Gate正常提交，禁止提交本地bundle/data/model。允许自有commit和正常push origin/loopscope；不改remote/main，不写外部部署Git仓库。保护core wrapper/strategies/cache/config及历史实现；仅最小D9旁路/launcher/必要版本适配/定向测试，需改protected先报告最小证据。

D9A acceptance及repair/source_publication是准入依据。目标是原D8配方在灵境的fresh复现，不以得到提升为通过条件。科学严格引用旧D8 handoff的科学/评分小节及D9A最新数据修订：Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c+对应tokenizer，thinking=True，Native/current_t K2 λ.5/fixed_t0 K3 λ.9三组×448=1344；原GitHub Main448原序、单rng20261008顺序shuffle，生成seed20261018+canonical_index。inclusive15:18、alpha1/beta0、cachefirst/decodefull、原rank1 FP32 SVD冻结方向；BF16 batch1、packing1、max_new_tokens32768、sampling .6/.95/topk20/minp0/repetition1、原EOS/template。无新窗口/seed/臂/长度/评分择优，不改为vLLM或TP。

全部1344 raw及预测完整闭合后统一gold；S2仅首个生成thinking闭合后final区域，未闭合/no_match/conflict计错，448分母不剔除。原两项exact McNemar/Holm、bootstrap10000 seed20261018。保存thinking/final/终止/长度及内存时间成本诊断。历史同题配置选择、单次采样及跨环境差异如实标记探索性，不把方法/硬件/torch差异单独因果化。原数据准备已接触答案角色，不能声称全程从未见gold；推理和评分屏障仍有效。

## 数据、模型与部署

统一资产根 oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/ 。已发布源只读复用：phase11/d9/20261021T085801Z/inputs/source/sealed/gpqa-main-56686c06/gpqa_main.csv，配套publication.json/cleanup.json。对应Jindo挂载核对后为/jindofs_temp/users/557030/tflt/...。运行包候选 .planning/phase11/gate_d9a_code_bundle_20261021_repair1/，仅代码；正式云端重新确认448/schema并用原builder建立gold-free pool和独立sealed gold，worker不读source/gold。不要重复下载/发布已有源。

模型只读 oss://sampool-bucket/deltalake/other_sample/users/270228/huggingface/Qwen/Qwen3-4B/ 。小metadata符合但缺下载revision记录，不能把目录名当原revision。授权最短来源查证：可读原下载repo/revision记录；如无，允许在灵境本Gate云端临时路径对该OSS资产与官方固定revision公开资产直接逐文件/流式字节比较（可从官方或国内镜像固定revision读取，无token、不新增digest、不下载模型Mac、不覆盖OSS原模型）。该来源核对可包含在获准短准备/预检任务内，先核对再模型forward。比较范围只需实际加载权重分片、index/config、tokenizer/chat/generation所需文件；仅metadata一致不能伪装权重相等。若存在差异或无法确定，向planning报最小科学选择，不能静默更换模型。网络/依赖查证并非自动Gate BLOCK，继续安全且有进展的准备。

emp_id557030、quota_project=h20_agi_large，总并发≤8 H20，优先现有H20-8x-960G；用户不限定显存，可按同quota合法可用H20规格选择并记录，不增加总卡数。真实demand_id先按当前账号相关需求/既有成功任务只读核对是否需要及归属；平台允许省略且核实无必选时可省略，不猜造ID。候选code_url/image/mount见配置与D9 runbook，复用已有通用OSS入口，不改其仓库或权限；相关平台需API时读alibaba-code README并whoami。保留镜像加速包、明确torch/CUDA/TF/lm-eval实际版本。

允许在tflt下fresh phase11/d9尝试root上传代码/配置/回执/结果，并只读回读；不覆写成功工件、模型和已发布源。不授予HPC2调度/旧Gate监控操作。配置未知结果先按exact任务名确认，避免重复提交。

## 执行顺序与资源准入

1. 完成模型来源和真实提交字段、生成fresh bundle/config；定向检查变化路径，上传并回读。D9A测试复用，不重复全套。
2. 用户已授权灵境合法短预检入口，取代本次不存在的HPC Slurm分区要求。可用1H20最小预检或8卡实例内有限并行探针验证拓扑，总分配不超8卡；整个预检含bootstrap总上限1740秒。必须同提交源码/镜像/模型/数值路径，验证import、模型/tokenizer、CUDA、三组loop/cache/lifecycle、写盘/S2正路径和真实平台rank路由。短自然EOS不能证明长序列容量。
3. capacity必须支持原prompt+32768，packing1、约20%实测/保守可解释余量。授权最小工程容量探针使用人工非评测token、真实cache/loop计算和明确的上尾KV形态，记录哪些实测、哪些按实际层/KV结构保守推算；不改变正式样本采样参数，不把强制人工长度输出算正式结果。先实测真实代表性cache/工作区，再给保守上界；不要无限长度扫描。若<30min无法容纳，报告具体边界及最小下一步，不假称通过；不得为省事用历史packing2成功作证。
4. 同路径预检与容量通过后，无需用户再次确认，直接8H20正式1344。运行前记录各准入证据和exact版本/资源，三组均fresh、固定题目/seed；不拿partial accuracy调参或停跑。每次正式attempt设明确time_limit（初始可86400秒），记录预计/实际成本；超时仅在授权同科学内fresh恢复缺失/无效条，不重算成功题。
5. 全量closure→封存predictions→独立调用gold评分→聚合报告及终态。人类报告放/Users/singularity/Desktop/资产/报告/phase11/下对应D9目录，本机只保存聚合，不下载完整raw/模型/题集。

## 修复、监控、验收

Agility budget：复用验收的D9适配，只补真实资源路径必要的最小容量/来源检查及已观察工程问题；定向测试并尽早真实预检，通过即全量。无digest、通用硬化平台或旧PASS重审。允许同科学下低风险依赖/launcher/serialization/挂载/调度/resource修复及fresh重试；保存失败，只取消确证本Gate失控/错误/重复job，绝不取消其他任务。预检关键路径变更后需重新最小预检；科学/原数据/核心/权限变化先向planning报告。审计修复一轮打包为默认。

真实任务存在后唯一executor-owned heartbeat：smoke10min/full60min；正式受理即覆盖排队。健康无变化静默，每次有界只读查job/必要日志/完成工件。job失败是attempt事件，先暂停monitor+唤醒exact executor做已授权诊断，不自动Gate BLOCK。终态先停monitor，send_message_to_thread给本executor的AUTOMATION_TERMINAL_RESUME并确认；不可投递则向planning发AUTOMATION_RELAY_REQUIRED。不得用壳循环人工轮询，planning不创建重复monitor。

交付exact源码/模型来源证据、云端输入448、24分片/三组1344完整并集、真实job与资源/耗时/内存、冻结评分与诊断、偏离、monitor暂停和终态投递。planning只查1–3决定性事实（版本/完整性/统计及失败异常有无），不重复全套。负结果可PASS；Gate结束停止，未经用户不加新实验。若只是缺普通操作权限先向planning给具体最小方案；真正BLOCK须给不可继续原因及保留状态。
