# GATE_B_FOLLOWUP_SCORERS_FINAL_AUDIT

2026-10-27；executor 01a1776a-bde8-7bb3-b04d-fbab73fb132e → planning 01a1774a-a09f-7100-834a-6aa8a756f91d。
Result=AUDIT_REQUESTED_WITH_ISOLATED_EXECUTION_GAP；仅planning裁决，未自行PASS。

已完成五基准评分接入、CPU合成验证与可复制隔离方案；真正AutoLogi/LCB执行验证受本机runtime缺失阻塞。依据本次handoff“若本机无可用隔离runtime，先完成非执行评分器和静态接入，报告最小环境缺口及具体可执行方案给planning”，没有在宿主运行native verifier/未知代码或pickle解码。没有启动正式推理。

## 源码与边界

repo=/Users/singularity/Desktop/tflt_digai/tflt，branch=loopscope。本Gate起始cacf686a57bc3df61bf8019d9124d3bf8c1d2de2；并行D推进至d2baa8e191b61c605b94b4404faa61a33473d933后，本Gate单目的本地commit=92f7677fdd029d6ae73edeb8ca91bd1f592ad95f，仅14个B专属新文件（audit_summary.json列全路径），无push。原.planning/README.md与phase11 control dirty及其他全部untracked保留。没有改旧phase12_scoring/v2、core、D数据/结果、A发布文件或planning-owned控制文件；无其他Gate执行或旧job操作。三个有界helper分别负责知识评分、逻辑评分、LCB静态adapter；executor负责统一接口、整合、环境检查、测试和提交，helper无Git/外部写/GPU/终态权限。

## 已真实验证

- 统一CLI scripts/loopscope/phase12_followup_score.py：显式identity+cell_id+rollout_id计划；先raw和独立盲提取封存，再显式gold关联。模型原文不改，Super主/作者两套决定一起封存。缺失与环境错误correct=null、保留计划分母并阻止完整accuracy；正式raw缺失不打开gold。纯格式/答案错误按规则false；逐行错误和summary原因完整保留。各benchmark不合并总体accuracy/family。
- AIME用户指定纯整数EM，0..999，前导零等价，明确final一致性、末box损坏/分数/小数/越界拒绝；每futurecell完整30*64=1920计划，均值accuracy而非pass@64/投票。没有替未来采样seed/mode或其他bench次数加默认。
- SuperGPQA明确final主口径适配4–10选项，纯合成冲突/无承诺/唯一文字/括号原文/小写均验证；固定作者对照AST与reference一致，保留five-shot首Question:前缀及全文fallback、regex优先级、globalA–J和作者小写捕获行为。每regex5s/作者outer125s、主5s；超时和工程错误区分。不看正式outcome选规则；5shot CoT overlay未改。
- Zebra作者lastcompleteJSON、House/列、lowerstrip/listfirst、完整网格主/cell辅评分在纯合成全对/错/缺格/坏JSON上通过。AutoLogi作者literal顺序/tuple保真/两个约束program投影（排除Traverse）已验证，但native程序尚未执行。LCB作者最后两fence提取、opaque request、两种模式等syntheticrequest和runner静态检查通过，但候选未执行。
- 使用Python 3.12.14纯标准库：29项有意义的targeted tests通过（exit0，3.728s；含独立CLI两阶段、1920分母、缺失/环境故障、作者AST一致性、timeout）；8个ownedPython模块AST语法检查通过，未调用native runner；CLIhelp、gitdiff--check通过。没有跑全仓回归。
- 完整30184 input/scoring同序唯一join/schema/可见答案域通过：Auto2458（英1575中883）、AIME30、Zebra1000、LCB167、Super26529。保留A选择的主集，不含ZebraMC3259。完整Super源options/answer_letter与5shot overlay一致。标签仅作schema搬运核对，未合成模型输出。
- LCB441公开case/schema可读，stdin105/functional62；557336352字节private字符串保持opaque，**私有case总数及内容schema未审核**。全30184“评分资产可加载”仅指JSON/已可见字段，不把它写成私有程序执行通过。

## 隔离环境实际缺口

shutil.which对docker/podman/colima/limactl/nerdctl/container均null；两个已检查Docker sockets不存在，Docker/OrbStack/Podman Desktop app均不存在。macOS有sandbox-exec，但未验证其满足合同，不当作现成等价runtime。未安装/改全局系统配置、未买/挂云资源。

`sandbox-check --decode-private`明确exit3：15个拟执行合成case中实际candidate/verifier执行0；2项仅为literal/空代码格式分支成立；所有需真实执行的13项未验证；167private完整审核false，首次缺runtime立即停止相同准入重试。不能将此称为sandbox或代码评分PASS。

最小可执行方案在docs/loopscope_phase12_followup_scorers.md：提供授权本地DockerCLI+daemon；空context用提交的Dockerfile构建Auto Python3.12.14+tqdm4.67.1、LCB Python3.11.14+numpy2.2.5+tqdm4.67.1镜像；按runbook运行同一sandbox-check，真实覆盖Auto多解/违约/程序error/20s timeout、LCBstdin/functional/WA/runtime/syntax/6s TLE/空code，及全部167 private解码schema/case数。镜像目前UNPULLED_UNVERIFIED；精确Python和依赖需在容器内实际回读。

Docker适配器要求localunix endpoint、networknone、readonly、nonroot、capdropALL/no-newprivileges、CPU1、Auto1GiB/LCB4GiB、pids64、tmpfs256MiB；仅最小runtime+固定作者scorer只读、单题stdin，无home/凭据/全包挂载；外层timeout删除exactowned容器。Auto20s/outer25s；LCB6s percase/作者7*N+5加10s容器启动包络；这些实现未在本机真实容器执行，不以flags或marker冒称隔离证明。

## 证据和命令

证据root=/Users/singularity/Desktop/tflt_digai/资产/报告/phase12/gate_b_followup_scorers_20261027T091418Z。
`tests_delivery.log`与`test_delivery_command.json`为最终29tests/exit0；`full_schema_check_v2.json`/`final_commands.json`为全量schema/exit0；`sandbox_validation_v2.json`/`final_check_2.log`为缺runtime/exit3；此前first/final日志保留。规则语义/源revision/精确命令在docs runbook，audit_summary.json为机器摘要。

最关键可复制命令：
```bash
PYTHONPATH=src /Users/singularity/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 -m unittest discover -s tests -p 'test_phase12_followup_scor*.py' -v
PYTHONPATH=src /Users/singularity/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/loopscope/phase12_followup_score.py inspect --package-root /Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_a_followup_20261027T045509Z/package_final --overlay-root /Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_a_qwen_alignment_20261027T065936Z/package --output FRESH_schema.json
PYTHONPATH=src /Users/singularity/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 scripts/loopscope/phase12_followup_score.py sandbox-check --scoring-root /Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_a_followup_20261027T045509Z/package_final/scoring --decode-private --output FRESH_isolated_validation.json
```

本次没有真实模型预测/正式score，没有运行Auto源验证程序或LCB候选/private反序列化，没有改变提示/次数/科学协议或访问D模型结果；没有HPC/SSH/VPN/browser/GPU/云调度/旧B/C/D14作业操作/OSS发布。未生成内容digest。

## 请求planning决定

代码与纯CPU/全量schema证据已交付；AutoLogi/LCB真正隔离执行和LCB167私有完整case审核是唯一材料性环境未闭合项。请求将该执行验证标为待环境/阻塞，安排可用的授权runtime后由同一B范围执行最小验证；不能仅凭这次静态接入放行“隔离评分已验证”或自动启动正式推理。无需新科学选择，不向用户绕行重复确认。终态会直接投递exactplanning并保存成功确认。
