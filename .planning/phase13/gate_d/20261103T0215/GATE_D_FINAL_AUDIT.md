# GATE_D_FINAL_AUDIT

Result: AUDIT_REQUESTED

Project/phase: LoopScope Phase13；Gate D Scoring-and-Conclusion。
Executor: 01a19d74-98b1-7f32-bc54-2f664cfa234f。
Planning recipient: 01a19b71-a6dc-7bb1-aaba-c3e385861a4c。
Requested decision: PASS / PASS_WITH_FIXES / BLOCK；本executor不自判PASS。

## Identity, authority and final state

已读取skill及references/protocol、AGENTS/new_device_handoff、control/plan、A/B/C acceptance、D handoff和C FINAL_AUDIT。初读control仍为C，只读等待；正式派发后重读，D exact ID与AUTHORIZED一致后才访问gold或写文件。

Repo `/Users/singularity/Desktop/tflt_digai/tflt`；branch `loopscope`；base `bf308cecf7551a66615523d5b446416d57549d9b`；final local commit `3c665b80b5b0da7917336934f608d5b1939a0ab8`。未push。基础祖先check exit0。

单目的提交只含4文件：

- `src/tflt/loopscope/phase13_scoring.py`：冻结配对统计。
- `src/tflt/loopscope/phase13_analysis.py`：封存raw诊断聚合。
- `scripts/loopscope/phase13_score.py`：精确gold join、mapping验证、评分和分析入口。
- `tests/test_phase13_scoring.py`：6项关键路径测试。

5项历史tracked dirty仍为`.planning/README.md`、`.planning/phase11/loopscope_phase11_control.md`、`src/tflt/__init__.py`、`src/tflt/loopscope/phase12_followup_scoring.py`、`src/tflt/loopscope/phase12_followup_scoring_knowledge.py`，本Gate未写入/暂存这些路径。全部历史untracked保留。规划/control/handoff、C seal和旧phase9–12工件未修改。新证据仅本目录；报告仅外层资产。

## Gold and completeness

首次gold读取UTC `2026-11-02T18:11:51.449302+00:00`，即北京时间11月3日02:11:51，正式派发后。
GPQA exact gold：`oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase11/d11/20261021T185735Z/inputs/formal/sealed/gpqa_main-gold.jsonl`。
原CSV：`oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase11/d9/20261021T085801Z/inputs/source/sealed/gpqa-main-56686c06/gpqa_main.csv`。
完整448 pool：外层`资产/数据/phase13/gate_c/restored_20261102/instruct-pool.json`。
依据D11 closure/alignment/gold_read_receipt定位；对全448原序执行既有shuffle seed20261008，核对identity、每个permutation、gold_letter、原CSV question、每个choices均一致，再筛128题。无子集重新shuffle。
LogiQA/BBH：外层`资产/数据/phase12/gate_a_20261026T0910Z/package/scoring/{logiqa2,bbh}_gold.jsonl`，按640面板identity精确筛256/256。读取完整gold文件但只评分面板。gold_mapping.json有全部640题直接证据。

唯一预测输入C sealed blind_extractions；3840唯一identity×arm闭合，raw status OK，无missing/invalid/duplicate。直接使用sealed提取，没有重新提取或语义裁决。3840/3840完成评分；1614成功提取、2226格式失败保留分母计错。LogiQA仅9/1536提取成功，主表与首段明确局限。

## Results and interpretation

GPQA Native/Loop/C2/A/B/B-MN正确数56/65/61/57/53/55，各N128；LogiQA为1/2/2/1/1/1，各N256；BBH为159/157/135/136/136/159，各N256。三基准不池化。

15双侧比较一个Holm family；bootstrap10000 seed20261102，BBH任务内swap100000 seed20261103加一，每比较重置PCG64。BBH四任务各64等权macro，micro附列且本轮相同。唯一校正显著项B−B-MN BBH：−8.984375pp，CI[−14.0625,−3.90625]，W→R13/R→W36，raw p=.0013199868，Holm p=.0197998020；其余14不显著。仅属于冻结输出协议，BBH提取率B53.90625%与B-MN63.671875%，不能归因语义能力。无显著正收益，不推荐胜者；小样本未显著不等于无小收益。

诊断全640×5×2 prefill、6400 decode aggregate、48×5×2实际谱、240 cross-step完整；Native N/A。全部适用标量/分层/空值计数和长表已输出。局部真实谱变化小；48题平均top1跨步cos各arm .675743–.675789，无B稳定性改善证据。48等stratum权重不可冒充640均值。头部跨步秩固定t0 gamma1，退化null保持，本次240方向/子空间null均0。B-MN自身轨迹反事实范数匹配，不声称跨组真实范数相同。未将诊断与correctness作因果关联。

成本复用C封存：4582179生成tokens、1661724 prompt tokens、57截断；正式42.721944GPUh、含预检42.866944GPUh是分配时长估计非账单。4444189/4444190已完成的历史记录，D未访问调度。4443931用户取消单列。模型UNVERIFIED_OSS_COPY、整卡连续遥测缺失、开发集历史已见、v1格式敏感且不同历史v2全部显著披露。

## Commands and checks

以下均cwd repo；`PYTHONDONTWRITEBYTECODE=1`。Python解释器为既有`../资产/数据/phase12/gate_b_20261026T1040Z/venv/bin/python`，未安装依赖。

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src '../资产/数据/phase12/gate_b_20261026T1040Z/venv/bin/python' scripts/loopscope/phase13_score.py --output '../资产/报告/phase13/gate_d_20261103T0215'
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src '../资产/数据/phase12/gate_b_20261026T1040Z/venv/bin/python' scripts/loopscope/phase13_score.py --output '../资产/报告/phase13/gate_d_20261103T0215' --analyze-existing
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src '../资产/数据/phase12/gate_b_20261026T1040Z/venv/bin/python' scripts/loopscope/phase13_score.py --output '../资产/报告/phase13/gate_d_20261103T0215' --diagnostics-only
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src '../资产/数据/phase12/gate_b_20261026T1040Z/venv/bin/python' -m unittest discover -s tests -p test_phase13_scoring.py -v
PYTHONDONTWRITEBYTECODE=1 python3 .planning/phase13/gate_d/20261103T0215/independent_check.py
git diff --check
git diff --cached --check
git commit -m 'Add frozen Phase 13 scoring and diagnostic analysis'
```

全部exit0；6 tests OK。独立复算从sealed/gold映射重建3840正确性、全主表、15项翻转及点差；McNemar精确一致。等64 BBH任务允许用精确符号翻转分布作独立检查，MC均落在5SE范围，正式p仍保留冻结MC。结果在independent_result.json、verification.txt。

工程修复：首次OSS cat读取exit0，但CLI附加elapsed footer导致直接逐行json解析失败（probe exit1，无评分输出）；适配器显式剥除精确timing footer后原命令路径完成。另有不存在路径/宽glob探索失败，改按真实文件定位；无科学修改或推理重试。统计和诊断分别由两个当前Gate窄subagent完成，主executor直接阅读、整合和验证；无子agent gold/Git/网络/终态权。

## Artifacts and actions not taken

人类报告：`/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/gate_d_20261103T0215/REPORT.md`。
同目录18文件：per_item.json/CSV、summary.json/CSV、comparisons.json/CSV、transitions.csv、loop_native_descriptive.json、diagnostics.json、diagnostic_{prefill,decode,detail,cross_step,resources}.csv、format_examples.json、gold_access.json、gold_mapping.json和REPORT.md。
证据：本目录independent_check.py、independent_result.json、verification.txt、本packet，送达后补delivery receipt。

没有GPU/新推理/云任务/HPC/SSH/VPN、模型下载、parser调整、gold消歧、旧人工裁决、全套历史测试、C token重审、内容摘要绑定、push、OSS上传或新增Gate。可提出独立格式校准与新数据验证方案但未执行。终态后等待规划一次轻量D验收与阶段综合审计；不自审整阶段、不归档聊天。
