# GATE_A_HANDOFF：MegaScience 理化生数据准备

2026-11-04。用户在本 planning 明确要求“先gate a数据准备”，授权完成 Gate A 的实现、灵境 CPU 数据准备、远端交付和验收；不授权 B/C/D 或 GPU。本文和 [control](loopscope_phase14_control.md) 的 exact executor 绑定共同生效。

## 身份、来源与工作区

```text
Project/Phase/Gate=LoopScope/14/A
Planning=01a1a694-bf18-72c1-b457-800c1c80cf38
Executor=01a1a6b2-475f-7731-a005-b285732e5e9d
Executor_title=第14阶段-Gate A-LoopScope-MegaScience-CPU
Executor_model=gpt-6-astra
Executor_thinking=low
Repository=/Users/singularity/Desktop/tflt_digai/tflt
Branch=loopscope
Planning_read_HEAD=014cb577e387fde976bf9b649d066f3577686c9b
```

按照 [$research-gate-orchestrator](/Users/singularity/.agents/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行，实际读取 skill 和 `references/protocol.md`。同时读取仓库 `AGENTS.md`、本 control、[Gate A 合同](loopscope_phase14_gate_a_contract.md) 和 [数据合同 v1](loopscope_phase14_contract_v1.md) 第 2–3 节。灵境提交读取 `/Users/singularity/.codex/skills/quake-train/SKILL.md`；监控读取 `/Users/singularity/.codex/skills/script-task-monitor/SKILL.md`。

已核分支、专用根及固定基点祖先；现有 `.planning/README.md`、Phase11 control、`src/tflt/__init__.py`、两项 Phase12 scoring 修改及旧 untracked 保留。变更前自行读取当前状态，不能 reset/stash/覆盖其他工作。旧设备路径按 `docs/new_device_handoff.md` 解释。

## 当前授权与冻结范围

执行 [Gate A 合同](loopscope_phase14_gate_a_contract.md) 的全部数据工作包及最低充分验证。用户此轮执行授权使原草案“待授权”范围生效，以本文具体资源和以下澄清覆盖草案里的等待措辞；不需要为同范围实现、远端读写、CPU 提交和低风险修复重复询问。

- 固定 MegaScience revision、显式三学科、非空 question/answer/reference_answer、原文模板、精确题干与完整 GPQA 题干包含排重、内部精确题干排重、可读行号 ID、seed/split 规则依数据合同第 2 节，不加入难度/语义筛选。
- 所有真实训练/GPQA 内容仅脚本处理，agent 只看 schema/计数/分位数/状态/聚合验收；禁止打印题面、解答、逐题文本日志、原始 token ID 或解码失败片段。
- 允许脚本读取并上传已有 gold-free pool，只投影 identity/question/choices。禁止 gold、option_source_indices、历史预测/正确率、完整历史评分日志。
- 建立完整合格候选及 8,192 上限的数据视图、1,500 dev 的共同 split，同时汇总 4,096/8,192/16,384 的长度保留量。约 32M token 前缀只作为规划候选清单和预算统计；不得称正式训练预算已批准或丢弃前缀之外其余可复用候选。
- 若固定字段/schema/数量与预期有实质差异，先输出差异汇总和原因，不读题解释、不换 main 或监督字段静默补齐。纯工程差异可直接修复。
- tokenizer 可从具名 `Qwen/Qwen3-4B-Instruct-2507` 的公开官方 metadata/小型 tokenizer 文件解析具体 revision 后固定，或经核对复用现有同模型文件；记录实际来源与 chat template。不得下载模型权重，不能把未核来源 OSS 拷贝冒称精确 HF revision。B 后续权重必须与该 tokenizer 相容。

## 路径、CPU 与外部操作

允许新增/修改 Gate A 合同中的 Phase 14 数据脚本、测试、配置和 runbook，以及 `scripts/loopscope/phase14_data_*` 辅助 launcher、`.planning/phase14/gate_a/<fresh>/` 小型代码包/配置/聚合证据。聚合中文报告放 `/Users/singularity/Desktop/tflt_digai/资产/报告/phase14/gate_a_<fresh>/`。规划控制与科学合同只读，需修订则回 planning。

远端授权新根：`oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase14/`，只在 `data/<fresh>/`、`gate_a/<fresh>/` 子根新建。对应 Jindo 候选根 `/jindofs_temp/users/557030/tflt/phase14/`；提交前核实实际 bucket/mount 映射，不能仅凭路径长得相似认定同源。允许代码/配置/小型 gold-free 输入上传、远端固定数据/tokenizer 下载、流式处理、写成品和独立回读。完整 raw/tokenized/逐行索引留远端；本机不存完整数据或模型。

最新CPU权限以 [操作补充1](loopscope_phase14_gate_a_operational_supplement_1.md) 为准：本Gate全部未终态/受理不明作业合计最多120 CPU、0GPU，可用经核实的更大标准CPU规格及其配套内存，或多个有界CPU-only作业；原16CPU/64GiB/单活动作业限制已被用户覆盖。单作业执行上限仍6小时。旧排队任务的现场复查、取消确认和fresh替换按补充1，不把宿主可见CPU当获配数。数据/代码暂存盘按实际需要核实，优先流式/远端持久化，不在Mac下载大数据。

历史提交链路只作定位，当前核验后可复用：

- `.planning/phase12/gate_b_cpu_bundle_v4_20261028T075256Z/submission.json`、`submit_command.json` 和 `docs/loopscope_phase12_followup_scorers.md` 的 CPU 部分。
- CPU-8、region=zhangbei、emp_id=557030、demand_id=10923，旧配置未显式 quota_project；检查当前身份/需求/权限，不继承 GPU quota。
- 历史镜像 `reg.docker.alibaba-inc.com/algorithm/quake:torch-2.10-cuda128-cudnn9-rocky9-train-v2.0` 曾配 CPU 使用；按当前可用性与依赖选择官方兼容 CPU 路径。镜像名含 CUDA 不等于申请 GPU。
- 历史 code_url=`git@gitlab.alibaba-inc.com:Yufeng_Intern/Big_Model_Intern.git hxt`、挂载 `["/jindofs_temp:jindo:jindo-lake3:/other_sample"]`。仅作为平台入口壳复用，实际运行本 Gate fresh 上传包，不修改该外部仓库或沿用 Phase12 评分命令。

允许 project-scoped 依赖安装在远端本次环境、新包上传、quakecmd/API 状态与日志聚合查询。阿里代码平台访问如确有必要，先读 `/Users/singularity/.config/alibaba-code/README.md` 并按其方式验证，不输出凭据。无需为本 Gate 安装本机 Docker、获取 HPC/VPN 或推送代码；不连接 HPC，不触碰旧任务。

实际下载故障后的传输修复按 [操作补充2](loopscope_phase14_gate_a_operational_supplement_2.md)：允许固定版本具名小型tokenizer及官方dataset metadata在本机脚本内存中转到fresh OSS；完整数据/权重仍不进入本机，不展示正文，不改变源revision。

每次提交在已核实字段或 manifest 写简短中文目的/数据/范围/输出，重提说明差异。先生成真实配置并核查一次后直接在本授权内提交；保留 task/job ID、配置、时间与状态，平台 NEW/RUNNING 不等于数据成功。受理不明先查实，禁止盲重提。

## 验证、修复与敏捷预算

本地只做 tiny 合成测试和配置/CLI 检查，真实批量 inspect/build/verify 均在灵境 CPU。接口和决定性检查按 Gate A 合同；命令可在保持同一语义的实现中细化，并记录精确命令/退出码，不为接口名字重构已有可复用代码。

最小增量是单数据 producer、独立成品 verifier 和小配置；合成测试通过即尽早进入真实 CPU 统计。只要求固定来源、过滤守恒、split/模板/mask/预算及持久化回读闭合，不加入语义复核、通用数据平台或重复全仓测试。

同 Gate、同科学/资源/路径包络内的 launcher、下载、依赖、序列化、输出或 CPU 工程故障由 executor 持续诊断并 fresh 重试；保留失败尝试，不覆盖成功产物。不因一次 attempt 失败发 Gate BLOCK。涉及数据规则/资源扩张/gold/不可逆删除时才回 planning 请求最小补充权限。

最多 3 个同时活动的有界子代理，可做代码/配置或只读聚合核查；不得读题、再委派、独立提交/取消任务、发 Gate 终态或跨 Gate。executor 独占整合、实际云操作和最终交付。

## 监控与交付

真实 job ID 返回后使用一个 executor-owned 后台脚本监控，读取状态/聚合日志。全量数据处理按 full 等待类，默认 60 分钟检查一次；短启动阶段可由 executor 做一次有界即时核查。正常无变化不唤醒模型，异常/完成才通知并恢复 exact executor。脚本不自行重提；终态停止该监控后由 executor 独立回读成品并判断是否修复。

监控 prompt/config 必须记录 Gate、executor、planning、job IDs、run root、终态条件与具体恢复路由；投递失败走 relay-required，不能只写“可恢复”。planning 不承担轮询。

最终向 planning `01a1a694-bf18-72c1-b457-800c1c80cf38` 送达一次 `GATE_A_FINAL_AUDIT`（或真正 Gate 级 BLOCK），保留工具送达成功；不可确认时输出 `TERMINAL_DELIVERY_UNCONFIRMED`。用户已通过当前 Gate 指令及明确调用的协作协议授权此 Gate 的跨线程 handoff/终态交付，不延伸到其他联系人或 Gate。

终态包包含分支/实际 revision/dirty、改动文件、命令/退出码、真实资源与任务 ID、远端根、数据各阶段聚合计数、dev/train/mask/token/远端回读验收、局限和未采取动作。executor 不自行 PASS。A 验收后保持聊天可见，B 仍锁定。
