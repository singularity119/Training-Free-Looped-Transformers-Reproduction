# GATE_B_FOLLOWUP_SCORERS_FINAL_AUDIT

Project=LoopScope Phase12；Gate=B_FOLLOWUP_SCORERS（灵境CPU真实执行验证补充）
Executor=01a1776a-bde8-7bb3-b04d-fbab73fb132e；Planning=01a1774a-a09f-7100-834a-6aa8a756f91d
Result=AUDIT_REQUESTED；请求planning依据实际证据验收，不自行宣告PASS。

实现及29项CPU测试先前已接受；本次原用户授权“允许提交灵境cpu”“让gate b做”，仅闭合AutoLogi/LCB真实隔离合成与167private schema。没有模型预测或正式评分，不进入C/GPU工作。初始源码92f7677，成功执行源码76cc25e0117e5e10d37bbfcc593bf3a0e3d55473；最终文档commit=fab40241843042acad0119cfe2dfe96fac51e822。Branch=loopscope。并行C提交8387116完整保留，本B执行文件在76cc25e到8387116之间无差异；旧dirty .planning/README.md 与phase11控制及全部untracked旧bundle保留。无push。

## 决定性结果

| 检查 | 独立回读复算 |
|---|---|
| 成功任务 | page4989973 / job4421534 / fission21255094；上海时间2026-10-28 16:01:02–16:05:01 |
| 实际退出码 | pip安装0；driver0；bootstrap0；completion0 |
| 合成 | 15/15分支：Auto7、LCB8；13次真实执行、2个格式失败不执行。Auto多解/input/constraint/verifier异常/20s超时，LCB stdin/functional正负/runtime/syntax/6s超时均符合冻结语义 |
| Private | 167唯一identity与A准备输入逐条同序一致；105stdin/62functional；441public+6099private=6540cases，每题2–52，全部完整case/schema有效 |
| 实际环境 | Auto Python3.12.14；LCB Python3.11.14/numpy2.2.5/tqdm4.67.1；作者LCB28fef95固定源码 |
| 实际节点 | CPU8单节点；父CFS quota800000/period100000=8CPU，内存25769803776bytes=24GiB；零GPU。104可见CPU/affinity不是获配104CPU |
| 逐题限制 | CFS1CPU；Auto1GiB/LCB4GiB，memsw同memory；pids64；tmp256MiB/shm64MiB；kernel控件读回且进程已实际入组 |
| 隔离 | 新mount/PID/net namespace，nonroot65534，CapEff/CapBnd0/NoNewPrivs1；网络仅lo且外连无路由；根/runtime/app只读，Jindo/home/凭据路径与环境不可见；只进最小runtime/适配器/固定作者源码及单题stdin |
| 清理 | 可信detached子进程实际启动，5s外层超时清理3个自有进程；13真实执行、全部167解码及探针的自有cgroup回读为空 |
| 时长 | 成功driver244.065秒；本次是工程执行验证，不是benchmark模型效果 |

6540指真实评分资产的case/schema解码核验，**没有对167题生成或执行模型解答**；真实代码执行仅合成13次，不能宣称6540个模型测试通过。

## 产物与命令

- Cloud run=/jindofs_temp/users/557030/tflt/phase12/gate_b/v4_20261028T075256Z
- OSS=oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/gate_b/v4_20261028T075256Z/
- Local bundle=/Users/singularity/Desktop/tflt_digai/tflt/.planning/phase12/gate_b_cpu_bundle_v4_20261028T075256Z
- 独立回读/复算=/Users/singularity/Desktop/tflt_digai/tflt/.planning/phase12/gate_b_cpu_bundle_v4_20261028T075256Z/executor_final_readback；independent_verification.json包含核验结果，synthetic_cases.jsonl/private_schema.jsonl为完整逐条证据。
- 报告副本=/Users/singularity/Desktop/tflt_digai/资产/报告/phase12/gate_b_followup_cpu_validation_20261028T082131Z；evidence/包含完整回读，不含private原始payload。
- 提交准确参数数组=submit_command.json；submission.json/receipt.json/status_initial.json；deployment.json/readback证据；bootstrap/commands.json含实际命令及退出码。
- 最新可消费runbook=docs/loopscope_phase12_followup_scorers.md，含实际部署和NamespaceSandbox统一API盲seal消费。默认CLI仍为Docker；已验证后端为linux_namespace_v1，不将未实测Docker镜像称已验证。
- 本次本地仅AST/差异核对及JSON独立复算（exit0）；先前29定向unittest通过，未重跑已成功云工作或全仓测试。未知代码/private从未在宿主执行。

## 失败尝试与修复

| Attempt | 证据与处理 |
|---|---|
| 4421298/4989735 | 可信能力探针完成：namespace可用、cgroupv1、外层Python3.12.13；没有unknown/private执行 |
| 4421446/4989885 | runtime部署成功，ldd检查缺少prefix/lib；后续baseline明确Tcl/Tk缺口并由精确prefix loader完全解析 |
| 4421477/4989916 | loader问题已闭合；原memory controller mount只读，建子组EROFS；保留原mount/父限制，在新driver mount namespace对新bind设置rw VFS标志 |
| 4421508/4989947 | 私有binds/子组限额已成功，preexec_fn入组异常opaque；原errno未保存。最后版本继承combined cpuset父effective cpus/mems（实测初始child为空），trusted_entry逐controller入组成功并保留errno机制。旧errno缺失不伪称已回溯证明 |
| 4421534/4989973 | 隔离/15合成/13执行/167private及全部cleanup通过，独立复算完成 |

每次失败均发生在unknown/private执行前，fresh路径保留全部尝试，未取消或重复结果不明的任务；只读新B任务及授权A资产。早期endpoint发现曾误做一次旧smoke4413527只读API请求，未使用其结果、无任何变更，已在p1 execution_notes记明，此后停止旧任务观察。

## 监控与职责收尾

唯一monitor phase12-gate-b-cpu-validation已删除。确认见observer_20261028T081512Z/terminal_evidence.json；self投递进入同observer turn的产品路由缺口已按协议转planning一次relay，确认均保留。没有存活B监控、不创建重复monitor。

本轮退出条件已由实际证据支持，请planning验收CPU验证补充并更新其control/acceptance。本B不改规划控制、不自行PASS、不代替后续正式评分或C推理；保持线程可见。后续换节点/部署仍需最小真实隔离probe，但无需重跑本轮已完成工作。
