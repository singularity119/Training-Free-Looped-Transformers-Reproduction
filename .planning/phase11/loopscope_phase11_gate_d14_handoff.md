COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR
GATE=D14
EXECUTOR_THREAD=01a1772d-3157-7f50-bcd9-c8313b4a9c0c
CANONICAL_TITLE=Gate D-14-第11阶段-LoopScope-Thinking2507长度32768对照
PLANNING_THREAD=01a15d9c-ee8b-7502-97b2-a40f732e00f5
GLOBAL_RESEARCH_THREAD=01a1771a-25bc-7223-839a-a13dbf586cc3
HOST=local
STATE=PASS_CLOSED_ORIGINAL_S2

## 2026-10-28 D14 原S2规划验收 PASS_CLOSED_ORIGINAL_S2

GATE_D14_STATE=PASS_CLOSED_ORIGINAL_S2

planning直接OSS回读closure/gold receipt/analysis，核对云端与交付分析一致，1344紧凑预测三组各448 identity、manifest1344唯一且610旧复用/734新生成、生成长度均值、准确率算术、exact McNemar/Holm2。closure23:52:05.168963先于gold23:52:51.691394 China。executor已全1344raw/tokenizer/绑定独立重放；planning未再次全raw重放、GT join或bootstrap。验收=/Users/singularity/Desktop/tflt_digai/资产/报告/phase11/gate-d14-thinking2507-32768-20261028/planning-acceptance-20261028.json。

原whole-output S2 Native266/C2257/F3266（每组448），C2 delta−2.0089pp/Holm .7240636，F3 delta0/Holm1，无正相对收益证据，不证明等价或显著变差。旧D10 8192正确164/188/186的正相对增益未在32768点估计保留，未检验跨长度交互。长上限触顶0/1/0；本批packing2正式完成及显存峰64.69GiB为观测容量，非普遍容量保证。当前4986609平台COMPLETED证据引用executor终态包，monitor已先暂停后删除。Gate工程与原S2交付关闭，不再推理/重提/监控。D13-final-choice-v1.0盲重评尚未执行，后续单独安排不混为本次原S2结果；旧D9–D13保持封存，模型revision未核实及同题探索限制保留。

## 2026-10-27 D14 h20_agi_large双并发续跑最新受理

planning直接核对gate_d14_submission_packed2_h20agi_20261027.json：16:38:53 China task4986609/model4418484/backend tj20261027163853-de995f09受理NEW，start/end/fission null。当前quota=h20_agi_large、正常H20-8x8卡、packing2/16独立batch1进程；source820c8001508baf5f3819cd65c24e388dad4c5368；root=oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase11/d14/packed2-h20agi-20261027T083735Z/。此任务替代旧4986460当前身份。executor已独立平台回读及IAB核实quota/规格/GPU8，planning本轮核对本地receipt，未重复平台查询。

旧4986460/4418338/fission21243232据executor确认用户STOPPED/start null/launch0/formal0，无新增记录。续跑源仍原4985562/source835371d，清点Native448/C2 162/F3 0共610，预计补734；最终有效复用数须云端逐条tokenizer/full-binding验证。保留原raw/source/job，成功记录不重生成，三组各448唯一闭合后gold。receipt中的resume_source allocation及模型provenance为历史来源，不能覆盖当前h20_agi_large资源授权。科学32768/greedy/seed/prompt/whole-output S2不变。

仅config/quota/root/metadata改变、runtime与已测packed2一致，executor报告复用37tests及11文件OSS回读通过。唯一monitor据工具确认ACTIVE/full60重绑4986609/root，保留双producer续跑路线。新packing2 smoke及长容量尚未观察，当前RECEIPT_ACCEPTED，不判运行或Gate PASS。

## 2026-10-27 D14 双并发续跑最新额度覆盖

planning直接核实executor用户消息01a17c81-059d-7f83-b0fe-718069f3ee24：“换为h20_agi_large 8卡重提，原任务我已经手动中断”。当前授权quota=h20_agi_large、正常H20-8x总8卡，保留packing2/16独立batch1进程与原科学及续跑要求，覆盖此前h20_agi_large_16。executor报告独立确认4986460/4418338/fission21243232 STOPPED、start null、该packed2 root launch/formal均0，唯一monitor已PAUSED；planning本轮未独立查询平台。

按用户授权fresh提交一次，仅配置/资源/root/receipt变更，不改runtime。直接只读续用原4985562/source835371d的旧记录，清点610条（Native448/C2 162/F3 0）仍须云端完整binding验证，有效成功记录不得重算；预计补734、三组各448完整闭合后gold。保留所有旧root，真实新受理后重绑同一monitor，不并跑、不新建重复监控。当前等待新回执，非运行或PASS。

## 2026-10-27 D14 双并发续跑已放行并受理

planning直接核实用户消息01a17c3e-4b17-7611-8f8b-b6305cf0ad0e：“4985562已经手动中断了，按准备好的双并发续跑包立即提交，已完成的不要重跑”。此前PREPARED_WAIT_USER_STOP限制已由明确通知释放。executor先独立确认旧STOPPING→STOPPED、暂停monitor并发布真实resume-release后，仅提交一次。

planning直接核对gate_d14_submission_packed2_resume_20261027.json：15:25:27 China task4986460/model4418338/backend tj20261027152527-f7af9686受理NEW，start/end/fission null。当前quota=h20_agi_large_16、H20-8x8卡、单节点16独立模型进程、packing2、batch1；source da7e9e6915af02f3f9b0b53e4b2a1a54a42ac32d；root=oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase11/d14/packed2-resume-20261027T070815Z/。新任务替代4985562当前监控身份；唯一monitor据executor工具确认ACTIVE/full60重绑新exact ID/root。

planning核对source-final-coverage.json：旧STOPPED后atomic complete Native448/C2 162/F3 0，共610/1344，预计补734；这是tokenizer验证前清点，最终有效复用数待云端逐条tokenizer/full-binding扫描。旧raw只读、保留原producer835371d及原job身份，成功记录不得重生成；只补missing/invalidserialization，两producer三组各448唯一闭合后gold。科学32768/greedy/inputs/seed/whole-output S2不变。37tests/11包回读为executor此前准入，planning本轮未重跑。新packing2 smoke及长容量尚未验证；当前RECEIPT_ACCEPTED，非运行或PASS。

## 2026-10-27 D14 并发续跑包待命：PREPARED_WAIT_USER_STOP

planning直接核实用户消息01a17c29-333b-7f90-9069-84aa10795dea要求同额度组同配置提高并发、先准备包，等用户手动中断并明确通知后再提交；01a17c2a-7552-7210-a1ca-668fb53cb746要求续跑已完成部分。当前唯一任务仍4985562/4417447，原normal8-q16 root及ACTIVE监控保持；不得把候选包当作已提交任务，不主动取消或催停。仅观察到STOPPED不足以触发提交，必须用户明确停完通知，之后独立确认终态。

planning核对待命submission-readiness.json为WAITING_FOR_EXPLICIT_USER_STOP_NOTIFICATION、submit_now=false、release_file_exists=false。候选source da7e9e6915af02f3f9b0b53e4b2a1a54a42ac32d；bundle=gate_d14_bundle_packed2_resume_20261027/；root=oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase11/d14/packed2-resume-20261027T070815Z/。同h20_agi_large_16/H20-8x8卡，packing2为16独立模型进程、各batch1，科学32768/greedy/seed/inputs/whole-output S2保持。executor报告37定向tests和11OSS文件回读通过，科学runtime未改；planning未独立复跑。Native/current_t观测单进程reserved最高41.234375GiB，双进程82.46875GiB仅投影，F3长容量及packing2长容量NOT_MEASURED；提交后仍需1740秒同job packing2 smoke。

用户通知停完后：确认旧STOPPED/CANCELLED，暂停旧monitor，记录真实通知并发布resume-release后一次提交、真实receipt后重绑同一monitor。停后最终扫描旧complete，逐条tokenizer/完整binding核验，成功旧raw只读复用并保留原producer/source，不伪装新生成；只补missing/invalidserialization，科学漂移failfast；跨两producer每cell448唯一且总1344闭合后才gold。看到用户停止时monitor进入WAIT_FOR_USER_RELEASE，禁止自动重试。当前无新受理，不判PASS。

## 2026-10-27 D14 正常8卡新额度组受理

planning直接核对gate_d14_submission_normal8_q16_20261027.json：09:21:08 China task4985562/model4417447/backend tj20261027092108-d358cfe0受理NEW，start/end/fission null。当前quota=h20_agi_large_16、gpu_type=H20-8x，总8卡单节点8独立worker/packing1；source835371d0f48f9a17ae588e07cd52248af4c4f67e；root=oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase11/d14/normal8-q16-20261027T011935Z/。executor已在内置浏览器新详情页实际核对quota/规格/GPU8/镜像/entry；此任务取代以下所有旧绑定。

旧4983357由用户取消，executor独立回读STOPPED/start null/launch0，旧证据保留。唯一monitor d14-thinking2507-32768据工具回执已ACTIVE/full60绑定新exact task/root。executor报告12项定向tests通过，8worker24shards1344唯一pairs、三方法synthetic覆盖、科学逐字段保持、start与tar一致、10OSS文件及receipt回读一致，runtime与旧包一致；planning本轮未重跑或独立查平台。科学Thinking2507/32768/greedy/prompt/options/seed/loop/whole-output S2/1344闭合后gold不变。仅RECEIPT_ACCEPTED，smoke NOT_YET_OBSERVED、长容量NOT_MEASURED，不判运行、完成或PASS。

## 2026-10-27 D14 最新授权：代码核验后h20_agi_large_16正常8卡

planning直接核实executor用户消息01a17aef-401d-7010-87d5-68ee12fc4ca1：用户已手动中断，要求检查代码后提交额度组h20_agi_large_16、8卡H20正常规格。当前quota=h20_agi_large_16、精确gpu_type=H20-8x、总8卡单节点8独立worker/packing1，覆盖历史h20_agi_large/640G资源要求。正常规格已由executor内置浏览器核实8×96G显存/96CPU/500G主机内存。

executor报告独立POST确认4983357/4415678/fission21233562 STOPPED、trainingStartTime null、当前root launch0，旧WAITING阶段未启动用户代码，不据此认定代码错误或代码完全无缺陷。executor已通过12项定向tests并只读审查启动/worker/bundle与1344覆盖，未发现缺陷；planning本轮核实人类授权，未独立重跑tests或查询平台。唯一monitor据executor已PAUSED；按用户授权fresh提交一次，新回执后重绑同一monitor。原科学Thinking2507/32768/greedy/prompt/options/seed/loop/whole-output S2/1344闭合后gold及1740秒同job smoke保持。等待新任务回执，不代表运行、容量或PASS。

## 2026-10-26 D14 最新8卡640G受理

planning直接核对gate_d14_submission_8x640_latest_20261026.json：23:02:18 China task4983357/model4415678/backend tj20261026230218-31769d4a受理NEW/fission null。当前quota=h20_agi_large、gpu_type=H20-8x-640G，总8卡单节点8独立worker/packing1，源d0a25b2aa1a45f22d3ddc3a269765358a4a02241；root=oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase11/d14/8x640-20261026T150126Z/。本次640G为用户明确指定，已按授权重提一次，覆盖以下旧任务当前绑定。

旧4982538/4415104/fission21231834据executor在Codex内置浏览器停止后两次独立回读STOPPED，0launch/0formal、未gold；旧root保留。唯一monitor d14-thinking2507-32768据executor工具确认ACTIVE/full60重绑4983357/root。仅config/resource/path/metadata变更，runtime不变；executor报告复用既有12定向tests，核8worker24shards×56=1344无重漏、synthetic三方法覆盖、10OSS文件回读一致，planning本轮未重跑或独立平台查询。科学Thinking2507/32768/greedy/prompt/options/seed/loop/whole-output S2/1344闭合后gold保持。当前仅RECEIPT_ACCEPTED，smoke NOT_YET_OBSERVED、长容量NOT_MEASURED，非运行/完成/Gate PASS。

## 2026-10-26 D14 最新明确授权：同额度组8卡H20-8x-640G重提一次

planning直接核实exact executor用户消息01a178b9-3374-7e83-a9ab-90a203c222f2：“相同额度组换成八卡 H20-8x-640G重新提交一次”。当前quota=h20_agi_large、精确gpu_type=H20-8x-640G、总8卡、单节点8独立worker/packing1。这次用户明确指定640G，覆盖下文normal4/no640限制及旧任务当前绑定；授权fresh重提一次，科学Thinking2507/32768/greedy/三组448共1344/whole-output S2/prompt/options/seed/loop保持。

executor报告旧4982538/4415104/fission21231834独立回读WAITING、0launch/0formal、未gold；唯一monitor已PAUSED。先按切换授权停止旧任务并确认STOPPED，再fresh提交，避免双跑，保留旧证据和成功输出。新真实job后重绑同一monitor。planning本轮直接核实人类授权，未独立查询平台；新8卡640G任务尚待受理回执，不代表运行或PASS。

## 2026-10-26 D14 正常4卡最新受理

planning直接核对gate_d14_submission_normal4_20261026.json：21:44:00 China task4982538/model4415104/backend tj20261026214400-8735859c受理NEW/fission null。当前quota=h20_agi_large、gpu_type=H20-4x、总4卡单节点4独立worker/packing1，无640G后缀。source2aebc87219177e3c960a258d7e6711500aa7e89f；root=oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase11/d14/normal4-20261026T134248Z/。此任务取代所有旧job当前绑定。

旧4981020/4413981/fission21228562按用户切换授权在Codex内置浏览器停止；executor报告两次独立回读STOPPED，0launch/0formal、未gold，旧root保留。唯一monitor d14-thinking2507-32768据executor工具确认ACTIVE/full60绑定新4982538/root。最小launcher/bootstrap4卡适配，原生成worker不变；executor报告12定向tests通过、12shards×112=1344无重漏、4worker synthetic覆盖三方法、10OSS文件回读一致；planning本轮未重跑或独立平台查询。科学Thinking2507/32768/greedy/prompt/options/seed/loop/whole-output S2/1344闭合后gold保持。当前仅RECEIPT_ACCEPTED，smoke NOT_YET_OBSERVED、长容量NOT_MEASURED，不判运行/完成或PASS。

## 2026-10-26 D14 最新用户授权：同额度组4卡重提

planning直接核实exact executor内用户消息01a1786f-8ea3-7031-ab27-51da0217279c：“4981020 换成同额度组4卡重提”。当前授权quota=h20_agi_large、标准H20总4卡、单节点4独立worker/packing1，精确H20-4x规格由executor核实，不用640G替代。覆盖下文8卡当前资源要求。科学Thinking2507/32768/greedy/三组448共1344/whole-output S2/prompt/options/seed/loop保持；允许最低充分4worker启动及12shards×112=1344无重漏定向适配，生成worker不变。

executor报告旧4981020/4413981/fission21228562独立回读WAITING、0launch/0formal、未gold，唯一monitor已PAUSED。用户授权切换包含停止旧排队任务；必须确认STOPPED后再fresh提交，避免双跑，保留旧root及取消证据，不记作运行故障。新真实job后重绑同一monitor，不增加监控。planning本轮核实人类授权、未独立查询平台；当前等待4卡受理回执，不代表已提交/运行或PASS。

## 2026-10-26 D14 正常规格8卡最新受理

planning直接核对gate_d14_submission_normal8_20261026.json：18:49:25 China task4981020/model4413981/backend tj20261026184925-3ff0ccaa受理NEW/fission null。当前精确gpu_type=H20-8x，无640G后缀；quota=h20_agi_large，总8卡单节点8独立worker/packing1。executor已在平台实例列表验证该规格为8张H20、每卡96G显存、96CPU、500G主机内存；planning本轮核对receipt，未独立重查UI。source2199fc19bd67b07590cabb9b5e0b5db8c45082f9；root=oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase11/d14/normal8-20261026T104848Z/。此任务取代下文所有旧任务当前绑定。

旧4980760/4413745/fission21227750据executor两次独立回读STOPPED、0launch/0formal，未重复取消，旧root保留。唯一monitor d14-thinking2507-32768据executor工具确认ACTIVE/full60绑定4981020/root，无第二监控。科学Thinking2507/32768/greedy/三组448共1344/whole-output S2/seed均不变；预测闭合后gold。executor报告8worker分片24×56唯一覆盖1344、synthetic三方法覆盖、10OSS文件回读一致，runtime未改并复用既有11定向tests；planning未重跑。当前仅RECEIPT_ACCEPTED：smoke NOT_YET_OBSERVED、长容量NOT_MEASURED，非运行/完成/Gate PASS。

## 2026-10-26 D14 最新直接授权：同额度组8卡，禁止640G

用户在planning直接要求“改用同额度组8卡”，随后明确“不要640g”。当前有效资源：quota=h20_agi_large、总8卡、正常H20规格，禁止H20-8x-640G。精确规格标识必须由executor查证平台/CLI，不凭旧记录推断。覆盖此前保留16卡640G的安排；本次切换授权包含先核对旧4980760/4413745状态及有效输出、必要时停止活动旧任务并确认终态、防止双跑，再fresh提交正确规格。用户已取消则不重复取消，保留已成功正式输出。其余科学配置不变；原唯一monitor先暂停、新受理后重绑，不能新建重复监控。如无可用正常规格，报告确切障碍，不静默改640G或quota。已向exact executor发送执行指令；尚未有新8卡正常规格受理回执。

## 2026-10-26 D14 最终保留决定与16卡受理

planning直接核实executor内用户消息：01a17798-fd8f-79b1-ab57-2fc9a2ee983d“不要640g”、01a17799-10b2-7911-ac2f-1c23a472f625“正常规格”；随后01a1779a-5de6-79b3-8bc9-862b2240a449“已经受理了就算了”、01a1779a-5e1e-7a40-adb1-355878cb6b3d“我看情况手动终止”。最新决定为保留已受理4980760实际H20-8x-640G任务，由用户自行决定终止。不得再将用户“正常规格”解释为明确指定640G；本次保留授权不等于今后默认规格授权。不得自动停止/换规格重提，用户取消不能自动重试或记作系统失败。

planning直接核对gate_d14_submission_16gpu_latest_20261026.json：17:44:04 China task4980760/model4413745/backend tj20261026174404-6e722e6e受理NEW/fission null，source766307b0e8e082b4b953f14046eadb5a01331fb1，quota=h20_agi_large，总16卡、双节点各8独立worker。root=oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase11/d14/16gpu-20261026T094331Z/。receipt中的normal96G等授权释义是提交时executor解释，以上用户最终决定优先。原4980549/4413565/fission21226812据executor独立回读STOPPED、0startup/0formal，旧证据保留。当前唯一monitor d14-thinking2507-32768据executor已ACTIVE/full60绑定4980760/root，用户STOPPED只报告并暂停、不自动重试。

正式科学Thinking2507/32768/greedy/1344/whole-output S2/seed保持，先全量预测闭合后gold；smoke尚未观察、长容量未测，不代表运行或Gate PASS。最新状态覆盖以下历史资源与旧job当前绑定；planning本轮未独立平台查询或重跑tests。

## 2026-10-26 D14 最新覆盖：改回h20_agi_large正常规格16H20

planning直接核实exact executor中的用户消息01a17796-cff7-7ae0-816c-23b895c62e83：“换成h20_agi_large 16卡正常规格h20重提，原任务已经取消”。当前有效资源改回quota=h20_agi_large、H20-8x-640G总16卡、双节点各8独立worker、packing1；覆盖下文8卡授权/受理的当前有效性，历史证据保留。Thinking2507原OSS、32768、greedy、三组fresh各448共1344、whole-output S2、prompt/options/seed/loop均保持。沿已有8/16卡bootstrap做最低充分配置/分片检查后fresh提交，旧生成成功记录不可重复计算。用户报告旧task4980549/model4413565已取消，executor正在独立核对终态及formal覆盖；planning尚未确认该平台状态，不重复取消。唯一monitor据executor已PAUSED，新真实job受理后重绑同一monitor。等待新16卡回执，不代表已受理、运行或PASS。

## 2026-10-26 D14 8卡新任务已受理

planning直接核对gate_d14_submission_8gpu_20261026.json：17:13:13 China task4980549/model4413565/backend tj20261026171313-0f11d01b，回执NEW/fission null；非运行或完成证明。source293ba9efa1c1de9250b808b6351bfa628aff4556；quota h20_agi_large_16，H20-8x-640G总8卡，单节点8独立worker。root=oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase11/d14/8gpu-20261026T091147Z/。科学保持Thinking2507/32768/greedy/三组448共1344/whole-output S2/原seed，先预测闭合后gold。executor报告11定向tests及10OSS文件回读通过，唯一monitor d14-thinking2507-32768已ACTIVE/full60重绑本task/root。planning未重跑这些检查或平台查询。smoke NOT_YET_OBSERVED，长容量NOT_MEASURED，模型来源仍UNVERIFIED_OSS_COPY；不判PASS。旧4980356为USER_STOPPED、0正式输出，4979942失败证据保留。

## 2026-10-26 D14 最新用户资源覆盖：单节点8H20

planning直接读取exact executor 01a1772d-3157-7f50-bcd9-c8313b4a9c0c中的用户消息01a17779-450f-78a2-96ec-889b419c390d（“换成h20_agi_large_16 8卡h20”）及01a17779-a0cb-7010-8b1e-763b12a6cc3c（“原任务我已经中断”）。最新有效资源为quota=h20_agi_large_16、H20-8x-640G总8卡、单节点8独立worker、packing1；覆盖下文历史16卡/双节点/h20_agi_large以及禁止改8卡的条款。8worker分片须核验三组各448共1344无重漏，bootstrap采用单节点路径。其余Thinking2507原OSS、32768、greedy、prompt/options/seed/loop、whole-output S2和预测闭合后gold均不变。继续现有最低充分工程修复/短smoke/fresh提交授权，无需重复许可。

历史attempt：4979942/4413080为FAILED，synthetic初始化/加载耗时导致短预算超时、无正式输出；4980356/4413411/fission21226323由用户主动中断，executor独立回读STOPPED，正式0记录、未读gold，不能记作再次运行失败。旧root保留。以上平台状态来自executor证据报告，planning本轮独立核实的是人类授权。唯一monitor d14-thinking2507-32768据executor已PAUSED；新真实job受理后更新同一monitor绑定，不新建第二个。当前等待8卡新受理，不代表运行、容量或Gate PASS。

# 授权与范围
2026-10-26 planning直接读取统筹线程用户消息01a1772a-5c06-7461-9e0f-4515c44210c1，明确要求本阶段规划安排独立执行线程，将D10一模一样重提、截断上限32768、灵境h20_agi_large总16H20。无需重复提交许可。执行者须实际读research-gate-orchestrator SKILL.md及references/protocol.md、quake-train SKILL.md，先核当前仓库/控制/本handoff。ordinary问题集中报planning；可在授权内最低充分实现/预检/提交与低风险工程修复，不自行选新科学配置。exact绑定及GO后执行；只有planning可判PASS。所有原D9-D13保持关闭。

# Motivation与唯一科学改动
原D10 task4954202/model4392075/source1fbcb92eadd6b1afd7eed2ff69a54a92c61807bb；长度上限8192下Native/C2/F3触顶226/178/186，thinking未闭合201/144/156。新最大新增token为32768（thinking+final合计），不保证每题自然结束。对照预算延长后方法相对Native增益是否保留，不预先归因为完成率或推理能力；同GPQA448事后探索。

原模型OSS只读：oss://sampool-bucket/deltalake/other_sample/users/270228/huggingface/Qwen/Qwen3-4B-Thinking-2507/；actual model/tokenizer revision继续UNVERIFIED_OSS_COPY，不复活旧来源比对。保持原模型/模板/native context262144/zero-shot单user原CoT正文、选项顺序与shuffle seed20261008、runtime seed20261018+canonical_index；enable_thinking=True、do_sample=False、num_beams=1、repetition_penalty=1.0。只改max_new_tokens8192->32768，不改greedy为sampling、不加输出约束、不改prompt。
原三组Native/current_t K2 lambda0.5/fixed_t0 K3 lambda0.9，window15:18 inclusive、block damped_euler alpha1 beta0 h1/K、cachefirst/decodefull、prefill+decode全程衰减、rank1 FP32 reduced SVD不center/normalize、current_t含t0/fixed方向t0冻结并从t>=1干预、decode方向冻结保持。三组fresh各448共1344，不复用旧Native、不延续旧KV或仅补截断题。完整raw/token/seed/EOS/length/think闭合/诊断final/cost保留。

# 资源与工程边界
指定quota=h20_agi_large，总16H20；沿D10 H20-8x-640G，双节点各8独立单卡worker，batch1/packing1，无vLLM/TP/continuous batching迁移。总卡字段与实际world/rank用当前CLI和平台回执核对，不能把16卡误作16个8卡节点。若quota/规格组合不可用，保留真实错误报告planning，不静默改为h20_agi_large_16/8卡/960G或停止别的任务。新job名expr_前缀。只对本Gate必要文件允许提交/推送，保留其他dirty；外部部署仓库不改、模型只读。
新代码/包/输入派生/日志/输出统一oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase11/d14/fresh-root/，源GPQA只读复用D9发布源或原D10 gold-free pool，并直接核对448原identity/顺序/options/input_ids（不带GT）。原D10根只读：.../phase11/d10/20261021T184046Z/。旧代码/工件不可覆盖。repo=/Users/singularity/Desktop/tflt_digai/tflt，项目目录为父目录。禁止HPC/SSH/VPN探测。无需新HF权重下载或来源比较。
最低充分工程验证：新旧配方逐字段比对仅长度和明确资源/路径/Gate元数据变更；检查长度常量/校验/worker/启动包均正确迁移，16worker双节点分片无重漏1344、rank路由/输入就绪。复用已验证dual-node框架，不造通用平台。做同实际启动路径短synthetic smoke（<30min、无GPQA gold），允许同正式job内部先smoke成功再正式，不需新增独立GPU预检job或反复审计已PASS代码。32768真实内存容量只以当前真实观测说明，短smoke不是长容量PASS；保守packing1且捕获OOM，必要低风险同科学恢复只补缺失/无效输出。未通过不得伪称通过。生成成功输出不能为工程修复重复计算。

# 评分与交付
原D10历史primary：whole-output S2，实际extract_s2(tokenizer.decode(generated_ids,skip_special_tokens=True))。final_span.final_text仅首个think-close后诊断，不可用来替代整段旧S2（D10二者13预测不同）。全1344预测闭合、identity验证后才读gold评分，完整448分母，独立两项paired McNemar/Holm及10000bootstrap seed20261018沿原D10。报告正确数/准确率/相对Native、旧8192对应增益、长度/EOS/未闭合thinking/final产生/成本与现有metadata，不把按事后完成状态筛选的子集当无偏因果对照。
本执行Gate交付完整原始输出与原S2即可；统一最终选择重评沿已冻结D13-final-choice-v1.0，终态后由planning安排明确盲提取和旧8192配对比较，不在生成worker中拿GT调整选择。不得仅凭S2结果更改未来提取规则或承诺已完成新口径评分。完整 raw供后续盲核验，旧D13首批与增补只读不变。

# 事件路由
实际受理即回传exact task/model/backend/root/源码/配置/初状态，不是运行或完成。真实job后创建本Gate唯一hourly/full60min heartbeat，健康无变化静默；exact D14 job/root/executor绑定，终态先确认暂停并按完成生命周期删除，交给同executor独立核验后发送唯一GATE_D14_FINAL_AUDIT给planning并确认送达。self-send如果仍进入heartbeat steering，向planning发送AUTOMATION_RELAY_REQUIRED，planning待回合结束仅一次relay，不重建monitor。真正阻碍报具体证据及最小解法；单job失败不是自动GateBLOCK。
允许最多3个同时有界subagent做当前工程/只读审阅，禁止子agent独立Git整合/远端写/GPU调度/终态/跨Gate/再委派。执行者承担整合、提交和唯一终态责任。不无条件等待新审批、不默默扩大任务。planning独立1-3决定性证据验收后关闭本Gate；不自动开展下一实验。
