# GATE_F_FINAL_AUDIT

Project=LoopScope Phase12; Gate=F_FIVE_BENCH_SCORING
Executor=01a19744-72df-74f0-a538-38bf02592fcd
Planning=01a1774a-a09f-7100-834a-6aa8a756f91d
Result=AUDIT_REQUESTED

执行交付范围依planning最新同Gate决定：保持冻结规则与31条invalid，不改为0、不修原生verifier/runner、不新增error-as-zero、不重提5835。计算已完成，不声称五套所有cell都有完整有效accuracy；请planning验收这一有限交付范围并作PASS/PASS_WITH_FIXES/BLOCK决定。

## 结果与分母

17035条全部评分计算结束：本地纯脚本11200条均有效；云端代码题5835条全部尝试，5804有效、31invalid。25个benchmark/cell组中17组完整、8组incomplete。逐组C+W+I=N；I>0主accuracy=null。报告提供[C/N,(C+I)/N]，仅为全分母数学不确定性范围，不是另一实测accuracy。无有效子集分母替代、跨bench池化或事后显著性family。

按Native/LoopK2/C2/LoopK3/F3：

- AIME C=101/98/92/97/91，N=240每组、I=0；AIME8均值非pass@8。
- Zebra C=799/754/730/725/733，N=1000每组、I=0；fullgrid主/cell辅。
- Super主C=340/336/319/342/326，N=1000每组、I=0；作者对照C=442/415/411/429/428，保持并列冻结口径。
- Auto C=876/865/855/856/859；W=119/131/139/139/133；I=5/4/6/5/8，N=1000；主accuracy均null。
- LCB C=61/51/55/48/50；W=106/115/112/118/116；I=0/1/0/1/1，N=167。Native36.5269%、C2 32.9341%；其余主accuracy=null。

31条不能统一称为数据缺陷或部署失败：Auto20条为原verifier缺少函数定义（cn685以及cn726/728/730各五组）；另8条候选触发原生IndexError/TypeError，按冻结规则依旧invalid；LCB3条作者runner IndexError，均functional，缺内部堆栈，具体触发根因未证明。详细identity/cell/error/源码路径行号/静态证据见invalid_diagnostics.json。早期将LCB无print误推断为stdio问题已纠正并及时通知planning，最终报告未保留该推断。

## 工件及运行证据

Local report=/Users/singularity/Desktop/tflt_digai/资产/报告/phase12/gate_f_20261101T1400/
Primary report=REPORT.md; structured=combined_summary.json; exceptions=INVALID_EVIDENCE.md+invalid_diagnostics.json; pure detail=pure/scored.jsonl and summary.json.
Cloud root=oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/gate_f/subset_20261101T1400/
Code detail=code/scored.jsonl; original small summary=code/summary.json; real probe=isolation_probe.json; bootstrap/commands.json and failure.json.
Task=5012158/job4439971; platform finalFAILED (scheduler_attempt1_terminal.json). CPU-8 single node,4 admitted namespace dispatch threads; B fixedPython3.12.14/3.11.14+numpy2.2.5+tqdm4.67.1; actual probe verified linux_namespace_v1 before candidate/private execution. Driver elapsed1474.068s; scorer exit3 means incomplete result, not lost execution. No retry.
Cloud detail stays cloud; only summary/probe/commands and31row error projection returned. Exceptions fetched using server-side OSS Select, exact query and read-only response retained in invalid_select_attempt.json. Existing C local700MiB file reused for pure scoring and targeted diagnostic inspection, never re-downloaded/re-extracted/audited in full by F.

## Source and commands

Authorized/final repo=/Users/singularity/Desktop/tflt_digai/tflt,branch=loopscope,HEAD=eedccbc92a4a4836909b7117c67828494cb52b5a. Existing dirty parsed-runtime files fromC,other .planning and historical bundles preserved. F is explicit new-file payload overlay, no commit/push. Direct payload/current source byte comparison for new scorer and two frozen runners passed; no digest manifests added.
Files added: src/tflt/loopscope/phase12_subset_scoring.py; scripts/loopscope/phase12_subset_score.py; scripts/loopscope/phase12_subset_cpu_start.py; tests/test_phase12_subset_scoring.py; this Gate-specific .planning directory for preparation,submission,monitor/report/evidence. No frozen score_one or parser semantics changed byF.

Commands and exits:

```text
PYTHONPATH=src:tests python3 -m unittest test_phase12_subset_scoring -v    #2tests,exit0
git diff --check                                                     #exit0
python3 -m py_compile scripts/loopscope/phase12_subset_cpu_start.py scripts/loopscope/phase12_subset_score.py src/tflt/loopscope/phase12_subset_scoring.py #exit0
PYTHONPATH=src python3 scripts/loopscope/phase12_subset_score.py --mode pure --inference .planning/phase12/gate_c_cpu_repair_20261101T0258/formal/external_readback_20261101/inference --seal .planning/phase12/gate_c_cpu_repair_20261101T0258/formal/external_readback_20261101/sealed_blind_seal.json --records .planning/phase12/gate_c_cpu_repair_20261101T0258/formal/external_readback_20261101/raw_and_extractions.jsonl --scoring-root /Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_a_followup_20261027T045509Z/oss_readback/scoring --output /Users/singularity/Desktop/tflt_digai/资产/报告/phase12/gate_f_20261101T1400/pure #exit0
python3 .planning/phase12/gate_f_20261101T1400/prepare.py                 #exit0
python3 .planning/phase12/gate_f_20261101T1400/publish_submit.py          #receipt success,exact argv in submit_command.json
python3 .planning/phase12/gate_f_20261101T1400/finalize.py               #25groups,C+W+I checks,exit0
```

## Monitor and protected state

script-task-monitor background watcher used no model for ordinary polling. CLI queue enqueued but resume lackeddaemon; installed standalone MCP child route also failed. Those failures were retained, not called successful. Active functions script bridge subsequently used the normal app tool to resume this exact executor, observed delivery confirmed. Event f5ccd994165ea1b429917929 acknowledged by ack file. PID32707 stopped,watch active=false,lock free,final_verification.json retained. No LLMheartbeat,newglobaldaemon,oldjoboperation or remainingFmonitor.

No GPU,inference,re-extraction,manual/LLMjudging,oldartifact deletion,unapproved source-verifier repair,error recoding,new Gate or self-PASS. Planning owns final acceptance; requested decision is acceptance of the explicitly bounded delivery above.
