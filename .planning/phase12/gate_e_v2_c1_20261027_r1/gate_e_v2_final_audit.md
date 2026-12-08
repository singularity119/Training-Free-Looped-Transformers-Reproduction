GATE_E_V2_FINAL_AUDIT
Project/phase: LoopScope Phase12
Gate/executor: E / 01a17b0a-5c3d-75b0-8d9c-0dfee59ae746
Recipient: 01a1774a-a09f-7100-834a-6aa8a756f91d
Result: AUDIT_REQUESTED，仅planning可验收
Authority: loopscope_phase12_gate_e_scoring_v2_amendment.md；已实际读docs/gpqa_final_choice_v1_protocol.md和gpqa_final_choice.py。此为用户看到v1中途结果后要求对齐Phase11 D13 final-choice-v1.0的修订；不是whole-output S2，不叫前瞻/从未看过数据。
Git起点: loopscope@c3ed3e5e5712bd66b4dc7dffb5dcbb0274f9ce4c
Git终点: loopscope@0271ff8319ade705978c535a41add30ebf75dc31
仅新增提交 scripts/loopscope/phase12_v2_extract.py、phase12_v2_score.py、phase12_v2_report.py；未push，原C/D14/Phase11/planning dirty保留。完整status起终分别starting_provenance.json/final_provenance.json。index.lock两次暂时阻止提交，未删锁；最终独立commit exit0。

覆盖与隔离：固定c1 16123（LogiQA7860、MATH2500、BBH5763），不读c2。新随机匿名视图13623适用原文，仅id/output/原生answer_spec，剥离gold、旧extract/score/correct、cell/config/index；private join隔离保存。完整适用集合统一脚本初筛，复杂冲突/无法确定承诺的样本实际全文读。用户E线程再次明确脚本优先后，停止扩大无冲突长文本人工，保留已完成决定，余下381先脚本筛267、再审114。全部决定有typed value/null、精确原文span、原因与真实method。
全部新提取13623已封存，pending=0；12669 deterministic_format_safe，954 full_output_blind_semantic_review。类型12669格式明确、863语义明确、69无承诺、20未解冲突、2标号文本矛盾。所有evidence跨度/合法域/membership无重复验证通过。没有根据gold改逐条选择。MATH2500原评分原样复用，final-box/MathVerify0.9.0依赖/超时不变。
新提取seal UTC: 2026-10-27T02:28:21.491181+00:00
其后首次gold访问 UTC: 2026-10-27T02:28:21.884576+00:00
完整评分完成 UTC: 2026-10-27T02:28:23.018417+00:00
(用户本地时间为Asia/Shanghai，机器UTC时序保留作直接证据。)

v2完整结果（BBH仅各自已保存子集micro）：
Native: logiqa2 1222/1572=77.7354%; math500 468/500=93.6000%; bbh 909/1154=78.7695%
LoopK2: logiqa2 1223/1572=77.7990%; math500 462/500=92.4000%; bbh 896/1154=77.6430%
C2: logiqa2 1205/1572=76.6539%; math500 463/500=92.6000%; bbh 913/1153=79.1847%
LoopK3: logiqa2 1214/1572=77.2265%; math500 462/500=92.4000%; bbh 883/1152=76.6493%
F3: logiqa2 1210/1572=76.9720%; math500 462/500=92.4000%; bbh 892/1150=77.5652%

v1完整保留，并在REPORT_V2/accuracy_v1_v2.csv逐组并列v1/v2正确数、accuracy、净评分恢复pp、旧错→新对和旧对→新错。这是评分识别恢复，不是模型能力提升。BBH LoopK2有1条v1对→v2错，同样保留，不只展示恢复项。
四项预声明描述性比较：LogiQA C2−Native -1.0814pp、C2−LoopK2 -1.1450pp、F3−Native -0.7634pp、F3−LoopK3 -0.2545pp；MATH -1.0/+0.2/-1.2/0.0pp。BBH分别共同identity N1124/+0.3559pp、N1133/+1.4122pp、N1120/-1.4286pp、N1130/+1.0619pp。不得直接相减不同N的BBH各自accuracy。
BBH任务覆盖未变：boolean_expressions250各组、causal_judgement187各组、date_understanding250各组、disambiguation_qa250各组；dyck_languages201/200/199/199/198；formal_fallacies16/17/17/16/15；其余21任务零覆盖。全27task正确数/实际N/源全量N已列CSV和报告。没有6511全套或macro主成绩，没有缺失记0，没有CI/p/12项Holm或阶段结论，没有跨benchmark总acc。

检查/退出码：格式安全合成case在真实应用前通过；choice/bracket辅助脚本另有合成验证及负例；最终py_compile exit0、git diff cached --check和diff --check exit0、seal/score/report各exit0。16123成员/分母、13623完整提取、MATH2500原样、所有状态加总和v1/v2净恢复与双向翻转加总均核对。纯准备时options schema误用dict曾TypeError，合成阶段修为原生list后通过，尚未应用真实输出、无gold；无评分语义修复。MATH预测parse_error7和no-final-box47保留原分母；本v2无重跑数学或新增timeout。一个有界只读工程检查无材料性问题。原数值/评分核心、C worker/launcher、control/contract/plan/handoff未改。

Report: /Users/singularity/Desktop/tflt_digai/资产/报告/phase12/gate_e_v2_c1_20261027_r1/REPORT_V2.md
Outputs: /Users/singularity/Desktop/tflt_digai/资产/报告/phase12/gate_e_v2_c1_20261027_r1
关键工件：summary_v2.json、accuracy_v1_v2.csv、paired_descriptive_v2.csv、bbh_task_coverage_v2.csv、per_question_scores_v2.jsonl、per_question_v1_v2.csv、blind/all.jsonl、sealed/final_decisions.jsonl、sealed/extraction_seal.json；review/保留脚本/人工决定/证据/旧筛选快照，user_workflow_revision.json与choice_conditional_screen_revision.json如实记录gold前流程变化。新提取seal后没有更改选择/规则。
Machine evidence: /Users/singularity/Desktop/tflt_digai/tflt/.planning/phase12/gate_e_v2_c1_20261027_r1
证据：extraction_seal.json、gold_access_started.json、scoring_complete.json、denominator_checks.json、seal/score/report.log、starting/final_provenance.json、commit_attempt.json。
未做项：无新推理/训练/GPU/HPC/SSH/VPN/browser、无OSS写、无job/monitor变更，无向C传成绩或影响C续跑，无下一Gate动作。UNVERIFIED_OSS_COPY、原生重复/反标签/源缺陷限制不变。
Decision requested: PASS / PASS_WITH_FIXES / BLOCK；请核对1–3决定性事实后验收。本E v2完成不表示C/D/Phase12完成。
