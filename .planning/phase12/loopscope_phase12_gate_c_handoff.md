COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR
GATE=C
EXECUTOR=01a178d6-056c-7992-9675-45cd06c8d6d0
CANONICAL_TITLE=第12阶段-Gate C-LoopScope-三基准完整推理
PLANNING_THREAD=01a1774a-a09f-7100-834a-6aa8a756f91d
STATE=AUTHORIZED_EXECUTION_GO

必须实际读 [$research-gate-orchestrator](/Users/singularity/.agents/skills/research-gate-orchestrator/SKILL.md) 及references/protocol.md，lingjing-h20-eval/quake-train技能、AGENTS、phase12 control/contract_v1/plan/resource_amendment_20261026。用户授权独立Gate协作及终态回送planning，需确认送达。用户最新资源修订优先于旧handoff及默认预检要求。

## 准入与授权
A数据已PASS，B CPU证据c8fad86370a1c441f1c9a8850d8060e8231b21ff：20tests/17subtests、8583实际tokenizer无截断、42915配置样本16rank互斥覆盖；GPU smoke尚排队，用户明确不等待、直接上全量。B以PASS_CPU_GPU_WAIVED关闭，不冒称GPU通过。立即准备必要正式启动改动、目标CPU验证并提交完整15面板；不要重新设立独立GPU预检或等待B作业。
repo=/Users/singularity/Desktop/tflt_digai/tflt，branch=loopscope；当前HEAD含并行D14新增commit，检查HEAD/dirty/A/B祖先，保护无关改动。B源码基点c8fad86只做依赖参考，不能reset共享工作区。
正式资源：quota_project=a100_agi_large_16，总16A100；实例A100-8x-640G，双节点8+8独立单卡worker，batch1/packing1，BF16、无TP/vLLM迁移。当前用户已授权提交，不再问确认。实例/额度如确实拒绝，查明并报planning，不改quota/卡数/卡型，不停止其他作业。B job4413527不取消、不监控、不复用结果；D14所有作业/监控只读保护，不接管。

## 科学与执行
严格沿contract_v1/plan，Qwen3-4B-Instruct-2507指定OSS副本UNVERIFIED_OSS_COPY，Native/LoopK2/C2current_tK2λ.5/LoopK3/F3fixed_t0K3λ.9；窗口zero-based15..18闭区间，block/full/cachefirst、alpha1beta0/h1/K及原rank1方向语义不变。三任务均8192greedy，无新prompt/stop/参数/方法选择，seed20261026+canonical_index。
输入仅拉 oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/data/gate_a_20261026T0910Z/inference/，不能递归父目录或scoring。全部8583题五组42915条fresh，优先LogiQA→MATH→BBH，可按资源并行；不因早期结果选任务。不得读gold或accuracy，raw与盲提取封存全覆盖后交D评分。
已知B实现包含H20设备校验、单卡smoke start和1740秒预算，需新增正式entry/bundle/config并最小适配Phase12 worker/launcher允许授权A100；正式不使用synthetic参数、256长度或smoke超时。16rank节点leader路由、模型/输入拉取就绪、包导入/依赖保护、每worker独立输出必须闭合。目标测试覆盖实际变动、16rank互斥/完整及resume只选缺失项，不重跑全仓或重审A。
直接提交全量，在同formal任务正常启动中核对16张实际A100、8+8 rank、CUDA/model/输入及首批完整写出。首批为真实实验可保留输出，验证后在同job继续，不另排GPU预检、不给测试score。预算保持8192且不缩短难题；当前8192长形态容量未实测，如实记录，保守packing1并捕获OOM。不要为填显存增加科学batch。

## 权限与恢复
允许新增/最小修改src/tflt/loopscope/phase12_*.py、scripts/loopscope/*phase12*、configs/loopscope/phase12*、tests/test_phase12*、docs/loopscope_phase12*、.planning/phase12/gate_c_*证据，以及外层资产/报告/phase12/gate_c_<attempt>。不能改planning control/contract/plan/handoff、wrapper/strategies/cache/config数值core或Phase11文件。若protected修改必要给最小复现和diff报planning。
允许单目的本GateGit commit及必要push，stage明确文件，保护他人dirty；若访问阿里代码平台先读/Users/singularity/.config/alibaba-code/README.md并whoami。允许部署fresh OSS users/557030/tflt/phase12/gate_c/<attempt>/，不覆盖/删历史/改ACL/外部部署repo；模型只读、本机不下载权重。禁止HPC/SSH/VPN/Chrome/UI，仅CLI/API及现有凭据。
同science/16A100/quota内低风险工程故障允许保留失败attempt后fresh修复/重投仅无效缺失项，成功记录不重算。无意义重复失败先诊断；不得以失败自动Gate BLOCK或私自换资源。只可终止本Gate已确认无效/失控进程以免继续花费，保留证据，不动其他job。提交响应不明先精确名查询不盲重投。实际GPU-hours/吞吐/峰值/OOM/累计attempt成本持续记录；没有当前实测不编造预算，首次稳定运行报告全量估时。

## Agility和监控
最小增量=从B五组路径形成A10016正式entry；最小检查=设备约束/正式参数/16rank输出/无gold/分片完整。检查通过立即提交，不做额外平台或防御测试。可最多3并发有界CPU/只读subagent，禁止其Git整合/远端写/调度/终态/跨Gate/再委派。
真实job受理立即回planning exact task/model/backend/root/commit/配方，明确受理不等于完成；创建唯一executor-owned full60min heartbeat，包含PENDING，健康不变静默。monitor终态先暂停/删除，再触发本executor继续核验/低风险修复，送达确认；失败用AUTOMATION_RELAY_REQUIRED。不要把一次job失败自动BLOCK。
完成交付GATE_C_FINAL_AUDIT：所有五组×三benchmark完整身份、raw/token和盲提取封存、解析/截断/EOS/长度/成本（不含correctness）、模型/runtime/source、job终态/monitor关闭、失败尝试和未做项。全部封存后由planning验收并独立派D关联gold，本Gate绝不自动score。真正跨科学/权限障碍报BLOCK并说明最小缺口。
