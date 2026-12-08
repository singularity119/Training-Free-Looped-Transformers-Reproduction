# 最终覆盖状态 2026-11-05

A5 task5026873/job4452343 COMPLETED 01:06:02–01:11:01，独立持久化verifier VERIFIED，executor聚合回读守恒一致。完整候选126120/8192视图126119/train124619/dev1500，32M前缀77205条32000636监督tokens。final_readback和GATE_A_FINAL_AUDIT.json位于a5目录，中文报告在资产/报告/phase14/gate_a_a5_jinja_20261104T165600Z/结果报告.md。
完成事件ack已创建，observer97803退出并锁释放，活动申请CPU0；watch-state完成事件agent_acknowledged/执行验证完成，规划待验收。不得重启监控或进入B。

# 最新覆盖状态 2026-11-05 00:56

A4 job4452282失败事件已ack，observer93604已退出并释放锁。平台FAILED 00:54:03。下载成功1,878,947,811bytes，inspect1253230行与理化生计数通过；build在真实tokenizer合成smoke处ImportError。相同transformers环境复现缺Jinja2，显式jinja2==3.1.6后合成模板通过。
A5 a5_jinja_20261104T165600Z task5026873/job4452343 NEW，data_jinja_v1.json；CPU32/128GiB/24worker/0GPU。新加真实tokenizer合成预检（完整数据读取前），复用a4远端raw/train.parquet，精确manifest repo/revision/file和字节校验后全量重新inspect，新输出根，不重复下载。source_path因此指向a4，输出根a5。未改变科学合同。
同一monitor已切a5并新启动，600秒直到真实inspect后改3600。完整数据只远端，禁止读题/gold。

# 最新覆盖状态（2026-11-05 00:33）

用户明确直接中断重提并亲自停止a3；API确认job4452040 STOPPED 00:31:02，证据a3/manual_stop_readback.json。旧任务是否卡死不能从旧遥测确认。
新a4_progress_20261104T163500Z task5026812/job4452282，NEW；CPU32/128GiB/24workers/0GPU。配置data_progress_v1.json。下载修复与测试见a4/repair_summary.md。完整数据仍只在灵境；curl云节点本地scratch传输，30秒进度、120秒停滞、30分钟单站、300秒Jindo发布限时。
唯一monitor旧PID75582已退出，新PID93604，active/独占锁/NEW成功查询已核。active.json已切a4，原a1 monitor目录不变。600秒启动检查；读取download_progress并对过期heartbeat报unknown告警，下载完成且inspect证据出现后改3600秒。
用户要求只允许内置浏览器；内置浏览器连续超时，不得再使用Chrome回退。当前重提通过CLI完成。规划已送达普通工程更新，尚无Gate终态。

以下为旧检查点，冲突以上述覆盖状态为准。

# Gate A 接续状态（2026-11-04 22:30）

## 当前身份与边界

- executor `01a1a6b2-475f-7731-a005-b285732e5e9d`；planning `01a1a694-bf18-72c1-b457-800c1c80cf38`。
- 仓库 `/Users/singularity/Desktop/tflt_digai/tflt`，loopscope，起点HEAD `014cb577e387fde976bf9b649d066f3577686c9b`。既有他人dirty全部保留；未提交或push。
- 已读取 research-gate-orchestrator及protocol、quake-train、script-task-monitor。实际权限见本阶段handoff/control/操作补充1、2。
- CPU总额最终口径：**运行＋排队合计≤120核**，标准CPU配套内存获权；0GPU，不训练、不读gold、不连HPC、不动Phase13、不进入B。
- agent只消费schema/计数/长度/状态等聚合，不读取或打印训练/GPQA题干、答案、逐题日志或原始token序列。完整数据、索引和tokenized产物留远端。不得新增内容摘要值。

## 当前真实attempt

- `a3_metadata_20261104T142500Z`：task/page **5026570**，job **4452040**。
- URL：<https://aispace.alibaba-inc.com/#/train/traintask/detail/5026570>。
- 已受理，最近NEW；尚未证明a3容器启动、数据下载或处理成功。
- 本地：`.planning/phase14/gate_a/a3_metadata_20261104T142500Z/`，含receipt/submission/package/config/small_metadata_staging/repair_summary。
- 远端代码：`oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase14/gate_a/a3_metadata_20261104T142500Z`。
- 远端数据：同前缀下 `phase14/data/a3_metadata_20261104T142500Z`；Jindo对应 `/jindofs_temp/users/557030/tflt/phase14/{gate_a,data}/a3_metadata_20261104T142500Z`。
- CPU-32单节点，标准128GiB待本attempt启动复核，24producer/24verifier worker分阶段串行。emp557030、demand10923、zhangbei、shm8、disk32。
- 官方镜像 `reg.docker.alibaba-inc.com/algorithm/quake:torch-2.10-cuda128-cudnn9-rocky9-train-v2.0`；平台入口壳 `git@gitlab.alibaba-inc.com:Yufeng_Intern/Big_Model_Intern.git hxt`，实际运行fresh挂载代码。

## 已失败尝试与修复

1. a1 `a1_20261104T132500Z`，task5026459/job4451929，FAILED，21:35:02–21:37:01，fission21361405。实测8CPU/24GiB/0GPU，挂载和依赖通过，下载URLError，未处理数据。
2. a2 `a2_cpu32_20261104T134000Z`，task5026483/job4451953，FAILED，21:49:01–21:52:02，fission21361463。实测32CPU/128GiB/0GPU，挂载和依赖通过。官方HF两次OSError errno99；镜像tokenizer.json成功11,422,654bytes，但tokenizer_config.json HTTP403，未进入inspect/build。两attempt的安全聚合证据在各自failure_readback目录；CPU已释放。
3. a3预置官方固定revision的5个小型tokenizer/config文件共15,881,430bytes及白名单dataset metadata：host内存直接到OSS，无本地文件副本、无权重或完整数据。操作补充2明确许可。完整Parquet仍只在灵境下载，正常入口先取得可读取响应，再流式写远端。镜像词表成功不代表Parquet可达；尚未验证a3修复效果。

## 唯一后台监控

- 固定目录：`a1_20261104T132500Z/monitor/`；active.json当前指向a3与job4452040，两个旧job已退役。
- 当前PID **75582**，已核ps命令、独占锁、active=true、一次NEW成功查询、outbox为空。旧PID66222/70906/74752均已停止并确认锁释放。
- 根据操作补充2最新例外，当前间隔 **600秒**（包括排队），健康静默不启动模型。
- check.py只查exact receipt的POST trainingJobInfoUrl与安全聚合文件。确认downloads_complete和真实inspect行数成功后设置processing_started；watch.py自动将同一配置切至3600秒并保存interval_transition.json，不仅凭RUNNING切换。
- 完成/失败通过已核实的 `codex queue --thread <exact executor> --message ... --resume` 唤醒。收到事件后读watch-state/outbox/latest，创建空ack-event文件，核实PID后停止observer，再独立回读/修复。CLI退出0不等于已恢复，接收确认才闭合。
- 不另开第二observer/agent heartbeat；正常无变化无需向planning例行回报。

## 代码与验证

- 核心 `src/tflt/loopscope/phase14_data.py`。
- `scripts/loopscope/phase14_data.py` producer，`phase14_data_verify.py` 独立回读，`phase14_data_start.py` 容器bootstrap，`phase14_data_stage.py` 小包上传，`phase14_data_submit.py` 一次提交/回执。
- 配置 `configs/loopscope/phase14/data_metadata_staged_v1.json` 为a3；data_v1与data_parallel_v1保留a1/a2配置。
- `tests/test_phase14_data*.py` 13项tiny合成测试已通过，含串行/双worker一致性。启动传输改动仅做受影响compile/diff检查，没有重复全仓测试。
- 本地测试解释器 `/tmp/loopscope-phase14-tests-20261104/bin/python`，Python3.9/NumPy2.0.2，另有oss2/PyYAML。远端固定numpy2.0.2、pyarrow19.0.1、transformers4.57.1、tokenizers0.22.1；不依赖torch，直接importlib核心绕过已有dirty包入口。
- producer与verifier使用spawn进程池、有界批次、按原行序消费；主进程全局去重/split/写盘。bootstrap核实际cgroup资源、零GPU、挂载，6h总限时；失败只记录安全异常类别。
- quake通用helper不认识training_inputs，但当前CLI help证明该参数与model_task_desc有效，因此直接argv提交，受理后只停止本地CLI等待器，从未取消云任务。

## 数据合同与最终验收

- 固定MegaScience revision `8df5586005374acba25aecc4f5469ce30fec605c`；预期1,253,230行，显式physics41,410/chemistry32,150/biology52,850。许可metadata为cc-by-nc-sa-4.0。
- 官方Qwen/Qwen3-4B-Instruct-2507 tokenizer revision `cdbee75f17c01a7cc42f958dc650907174af0554`。
- Main448已有gold-free源由脚本只投影identity/question/choices，448唯一identity、4非空选项核验通过；无本地新增题目副本。
- 固定NFC/空白规范化、Main448完整题干机械排重、内部题干最小源行号保留；全候选含超长者保留。8192视图、1500dev、PCG64 seeds1400/1401与32M最短完整样本前缀均按合同，前缀仅规划候选。
- 正常完成后只回读白名单聚合：inspect.json、summary.json、verification.json、tokenizer_evidence.json、source_manifest.json、config和bootstrap资源/mount/commands/complete/failure/network_events。不得向agent获取eligible.parquet、removed/metadata JSONL或逐行ID文件。
- 验收关注源计数、互斥过滤守恒、长度曲线、train/dev规范化题干交集0、mask/监督token/预算、持久化独立回读。verifier全量检查结构与GPQA残留，首末各32条重分词；不声称语义零污染或答案质量。
- 当前没有Gate终态，只发过普通回执/修复更新。最终必须向exact planning发送唯一GATE_A_FINAL_AUDIT（或真正Gate级BLOCK），保留送达成功；不得自行PASS。attempt工程失败持续fresh修复，不自动BLOCK。
- 人类报告放仓库外 `/Users/singularity/Desktop/tflt_digai/资产/报告/phase14/gate_a_<fresh>/`，机器证据放本Gate目录。

## 用户要求的技能更新已完成

quake-train中明确CPU运行＋排队合计口径与120核示例（不是所有任务固定配额），parallel-nastable、H20、PPU技能引用此规则；distinct `.agents` PPU副本也同步。5次quick_validate均通过。规划control已同步最终澄清，当前任务资源无需改变。
