# Gate C：双kernel双位置校准采集

最新覆盖：须同时读取 `loopscope_phase13_2_gate_c_sdpa_amendment.md`。本C扩展为先eager后SDPA的四组采集，共1464(group,identity)；下文732/eager-only仅指第一波。C不承担D选窗；同一executor继续，资源每波两路各8A100，总并发最多16。

```text
COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR
PHASE=13-2
GATE=C
EXECUTOR=01a1e59a-9e0f-76b0-84c4-5cdba42fac22
CANONICAL_TITLE=第13-2阶段-Gate C-LoopScope-Calibration-Acquisition
PLANNING_THREAD=01a1e477-3590-7042-ae01-13cb36a554ea
MODEL=gpt-6-astra
THINKING=medium
```

按照 [$research-gate-orchestrator](/Users/singularity/.agents/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行，实际读取skill及references/protocol.md、AGENTS、control、contract_v1、plan、gate_b_acceptance与debug_reporting_policy。用户明确两路线选窗都做，并指定“两路各八卡，a100_agi_large_16”。B已PASS，仅复用关键路径证据不重审。绑定并收到启动消息后执行。

## 身份与冻结范围

repo=/Users/singularity/Desktop/tflt_digai/tflt，branch=loopscope，base179ce15717c9523e47075ad96f6bbb4dc03d3d3a。先核验根/branch/HEAD/祖先/status，保留旧dirty。目标native/fused各366条Native生成及P0/Panswer轨迹，共732(policy,identity)。同policy两位置来自同一生成；无loop/谱干预、正式2143题评测、gold或准确率访问，不选择kernel/窗口。

唯一输入gate_a/data/membership_v2_logiqa256/calibration.jsonl：MMLU70/LogiQA256/GPQA20/BBH20，保留正文/示例，用已验证tokenizer重新渲染；不含目标gold。模型只读用户OSS Qwen3.5-4B，BF16、eager full attention、TF5.3.0/Torch2.10.0+cu128、B通过的两policy、greedy/max_new_tokens8192、thinking=false、EOS248046/pad248044。跨policy不等价，禁止混合平均、替代缺失或放宽原容差。

Anchor固定base179ce157的locate_answer：末尾显式Final answer:/Answer:/So the answer is及任务允许字母/True/False，最后承诺后仅空白；不同显式值冲突记ambiguous，未EOS预算耗尽一律missing，即使末尾貌似完整。无gold/语义人工修正，原始IDs定位并记录merged-marker/边界缺失。这是位置协议，不是正式评分。

## 执行顺序与准入

1. 实现最小worker、逐identity落盘/续跑、分片与validator，复用B原生生成/探针/dispatch。batch1独立cache，Panswer按本policy原始IDs单token cached replay，不重新生成或no-cache整段代替。保存H/KL共33边界、token IDs/文本、位置/stop/缺失原因及资源与来源；不保存全时间hidden或每步全词表logits。
2. 两policy分别先用冻结最长prompt校准样本MMLU validation58跑完整预算8192及anchor/replay/落盘/回读，成功且路径未改的结果计入366。若过早EOS不足以检验上尾，用无gold合成/固定teacher-forced序列单独验证1914+8192缓存形态与late replay；工程数据不计科学成员。不得以B的128token短测定packing。单次预检目标<30分钟；同commit/launcher/environment/producer变化必须最小真实检查。
3. 用户本Gate明确各8卡保障组：在这两任务内先做上述必要预检，准入通过再扩到每路8卡分配成员，不另外申请第三套卡。每卡先1worker，记录实际GPU峰值/吞吐；只有上尾形态与并发实测支持时才有界同卡packing，保留瞬态余量、独立模型/cache/输出，不改batch/精度或共享tensor以填卡。无法安全准入则报告材料障碍，不直接开全量。
4. 每路稳定分片/worker pool处理366。样本完成记录验证后才计有效，失败仅补缺失/无效pair，fresh路径保留旧证据，不重跑已有效样本。科学截断/anchor missing不触发重试或补题。
5. 独立回读732成员、finite H/KL、P0覆盖、Panswer状态/位置、两路线身份一致、无gold、所有job/monitor终态。报告每route/bench/stratum覆盖与缺失、两位置/两路线共同集合，供D控制组成差异。

## 资源、部署、成本

native/fused各A100-8x-640G总GPU8，quota_project=a100_agi_large_16，合计16；此C专属指令覆盖普通预检默认小池规则。不是延续B每任务只用1卡的特例：必要准入后有效使用各路8卡。两路共同commit/environment，actual GPU与dispatch须核验。

镜像reg.docker.alibaba-inc.com/algorithm/quake:torch-2.10-cuda128-cudnn9-rocky9-train-v2.0；checkpoint只读/jindofs_temp/users/270228/huggingface/Qwen/Qwen3.5-4B/；挂载沿B。包前缀/jindofs_temp/users/557030/tflt/p132c<版本>/，对应sampool-bucket/deltalake/other_sample/用户557030 OSS；输出/jindofs_temp/users/557030/tflt/phase13_2/gate_c/<policy>/<fresh_attempt>/。允许本Gate包/校准输入上传、输出/日志读取、/tmp隔离依赖，不覆盖旧工件。平台Git入口hxt-tflt，同repo已核验gitlab兼容code_url可复用；不push全项目，阿里API若用先读本机README。

粗估：若732条都到8192且全部同长度replay，以B约27–29tok/s线性估计约115–123单worker小时，16卡各1worker约7–8小时，另加加载/预填/调度；答案早停/无anchor会减少，长期实测未知。预检后将实测估计写manifest。全量截止按剩余工作/吞吐/余量明确设置，不能沿用B提交+25min杀掉全量。显著超估计或无实质进展才报planning，不擅缩科学预算。仅可停止自己新建C异常/无进展作业且使用已核实机制，不猜API，不取消其他任务；程序退出不冒称资源释放。

## 文件、调试与交付

可写src/tflt/loopscope/phase13_2/、scripts/loopscope/phase13_2/、tests/test_phase13_2*.py、docs/loopscope_phase13_2.md、.planning/phase13_2/gate_c/及外层资产/数据/phase13_2专属新目录。规划control/contract/plan/handoff、旧wrapper/cache/runtime只读。自有代码单一目的commit，不push、不提交他人dirty/模型数据日志；无SSH/HPC权限。

遵循DEBUG_POLICY，在冻结科学/资源内有根因的低风险修复及fresh retry自主推进，不机械同因重投或重跑有效样本。可最多3个窄subagent，无nested、调度/远端写入/Git整合/终态权。Agility budget是最小worker+validator；targeted tests覆盖身份分片/回放/续跑正常路径，长准入通过即采集，不建通用框架、不重跑A/B全套。

读取script-task-monitor，唯一executor-owned job集合脚本正常静默、失败/完成唤醒本executor并ACK；无模型定时轮询，planning不heartbeat。普通失败/修复/受理不回报；最终GATE_C_FINAL_AUDIT或真正BLOCK送planning01a1e477-3590-7042-ae01-13cb36a554ea并保留可见确认，失败输出TERMINAL_DELIVERY_UNCONFIRMED。

验收三项：两路线冻结环境与长形态准入；732成员/探针/缺失口径完整；终态作业与成本证据。C不做D选窗/最终图、不自行PASS/跨Gate；D独立线程完成每路五图及路线/位置比较。
