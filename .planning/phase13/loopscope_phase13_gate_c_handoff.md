COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR

# Gate C — Preflight-and-Development

按照 [$research-gate-orchestrator](/Users/singularity/.codex/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行；实际读取skill及references/protocol.md，并读取quake-train、script-task-monitor及其integration说明。exact executor见control；标题第13阶段-Gate C-LoopScope-Preflight-and-Development。规划收件人01a19b71-a6dc-7bb1-aaba-c3e385861a4c。问题及权限向规划报告，不擅改科学；终态GATE_C_FINAL_AUDIT/真正BLOCK须可见投递确认，失败给TERMINAL_DELIVERY_UNCONFIRMED。用户授权逐Gate派发及回送验收，仍不许自行进入D。

## 准入与科学

Repo /Users/singularity/Desktop/tflt_digai/tflt，branch loopscope；基点c1dca93ddd4f8c6345c55a76e89cecb5f8af11b6。先读AGENTS/new_device_handoff、phase13 control/plan、A/B acceptance与证据、docs/loopscope_phase13.md。核对live revision/dirty，保护既有5项及所有历史untracked。A/B PASS仅表示准备/本地实现闭合。

冻结640身份、48诊断、Native/LoopK2/C2/A/B/B-MN共3840 fresh生成，GPQA Main128、LogiQA256、四BBH各64，panel来自gate_a/panel.jsonl。参数/prompt/parser按A acceptance与phase13 config；不改8192、greedy、BF16、batch1、inclusive15:18、K2/h.5、cache first、block/full、current_t、局部目标行、lambda.5/gamma1。不得扩K3/数据/网格，不读取gold/correctness，不根据输出换parser。不重用旧正式预测。

## 工作顺序与正式准入

1. 恢复原gold-free GPQA完整448 prepared pool：/jindofs_temp/users/557030/tflt/phase11/d11/20261021T185735Z/inputs/formal/instruct-pool.json。可只读历史精确来源及相关目录元数据定位OSS映射，不能递归下载父目录或gold。通过现有灵境/OSS凭据读回；必要可在本Gate小卡池单卡短任务内复制此文件到fresh输出。原448选项shuffle保持，核对身份/题序/prompt/token IDs后取128，不能从输出反推或用含答案CSV重建。找不到原pool回报最小缺口，继续独立环境工作。
2. LogiQA/BBH使用本地既有inference文件或只读 oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/data/gate_a_20261026T0910Z/inference/ 对应文件；禁止scoring/gold目录。核对全640未截断输入与tokenizer兼容。
3. 模型只在云读取 /jindofs_temp/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507 及其已有OSS映射；本机不下载权重。记录配置/tokenizer/实际运行库，来源仍UNVERIFIED_OSS_COPY，不伪造HF绑定。六组同副本/镜像/运行时与同卡型，避免A100/H20组别混杂。
4. 最小代码增量：补phase13 worker明确pair选择、预检/正式launcher、缺失项fresh续跑、覆盖检查。启动包自包含，用直接文件证据与revision，不生成内容摘要绑定。只测试变动入口/互斥覆盖，不重审A/B。
5. 必须通过同commit/launcher/环境/模型/producer路径的<30分钟灵境GPU端到端预检。优先小池单卡A100省略quota_project，H20可选；灵境不套用HPC debug分区名，不继承Phase12预检豁免。预先选冻结面板中输入token最短identity（并列panel_index），覆盖六组、原8192/EOS预算，验prefill/decode/cache/SVD、写出及诊断；超时保留失败，不缩短预算伪装通过。输入schema渲染检查覆盖三类任务。记录预检估计/实际elapsed与job。
6. 功能通过不代表最大shape容量。按prompt长度预先选上尾identity及B/B-MN验证峰值，可作为正式可保留canary，保持预算。按直接峰值/吞吐及瞬态余量选有界同卡worker，每worker batch1、独立模型状态/输出。换卡型或runtime重做相应预检。全量前将具体quota/卡型/申请和实际并发、GPU-hours估计写receipt并回送规划进展，无需重复批准。
7. 正式全部3840唯一pair；合格正式canary纳入，预检单列不混；成功pair不重算。输出raw/token、冻结无gold提取、诊断、时长/显存/OOM/申请和实际卡时、失败attempt与覆盖表。基础设施无效与解析失败分开。全部封存后送C验收，不关联gold，D负责评分。

## 资源及权限

灵境A100/H20；小池省略quota_project单卡；保障组严格前缀a100_agi_large*或h20_agi_large*，例如a100_agi_large_16可用。按control大盘实时保障预扣余量、合法规格及吞吐选择；保障组按最小适用多卡规格申请，可实际单卡预检。正式申请数量在实时余量内并对640题工作量合理；先报告预计卡时，明显异常耗费或实质不确定性报规划。不得继承历史16卡，不接管其他作业。

授权真实提交、读本Gate日志/状态、必要数据与代码上传、独立失败attempt低风险修复/重试，只补缺失/无效pair。只可取消本Gate确认无效/失控/被替代的任务并保留证据；用户手动停止须核其意图，不自动复活。响应不明先查同名真实job，不能盲重投。

云写根 /jindofs_temp/users/557030/tflt/phase13/gate_c/<attempt>/ 与 oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase13/gate_c/<attempt>/。本地写 .planning/phase13/gate_c/、外层资产/数据/phase13/gate_c/、资产/报告/phase13/gate_c/；代码只phase13模块/脚本/配置/测试/docs，允许新增.sh及监控脚本。文本apply_patch。仅本Gate明确文件单目的本地commit；用新OSS运行包部署，不推送夹带他人历史提交的分支。禁止改wrapper/strategies/cache/旧phase9–12及旧dirty；需旧路径适配先给最小复现向规划申请。

HPC/SSH/VPN禁访；浏览器只iab，优先CLI/API既有凭据，不导出凭据/改ACL。阿里代码API先读用户指定README并whoami。模型/历史输入只读，新输出write-once。

核对灵境官方兼容NVIDIA镜像、实际pull/容器/Torch/CUDA/Transformers，不拿Nebula镜像冒充支持或静默替换vendor栈。每次提交附中文目的、模型/数据、范围与产出，重提说明差异。参数依据实际CLI。受理、RUNNING、GPU主程序及完整产物分别证明。

## Agility、监控与交付

最小增量仅执行/恢复入口；针对性测试后即真实预检，不建通用框架或防御矩阵。规划验收仅覆盖/封存、真实科学路径/诊断、终态/成本；跨Gate报告D末审计。最多3并发窄subagent，无GPU/远程写/Git整合/terminal/再委派权限。

使用script-task-monitor后台脚本，唯一executor-owned观察者，非定时agent。正式真实job受理即监控含PENDING；短预检稳定RUNNING约1分钟后需监控，提前结束无需。正常静默，smoke10分钟/full60分钟有界检查。异常/完成唤醒exact本executor，保留queue入队与executor ack，不把exit0当已恢复；终态先停止旧观察目标再诊断/补跑，失败以AUTOMATION_RELAY_REQUIRED回规划。观察者不重提，不动其他监控。配置exact executor/planning/job/root/下一授权动作及fallback，核验PID/锁/一次真实查询再闲置。主机休眠限制如实披露。

同合同低风险修复不按次数机械BLOCK；保留失败，新路径重试。普通验收最多一轮合并材料性修复。不可安全继续或需科学选择时BLOCK。终态含最终revision/dirty、job/卡型/quota、路径、命令退出码、完整成员和attempt成本、诊断与封存提取位置、监控关闭及送达确认。结束聊天保留不归档。
