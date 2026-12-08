"""Consolidate already scored windows without re-running extraction or scoring."""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

root=Path(__file__).parent
repo=root.parents[2]
out=repo.parent/'资产/报告/phase13_2/gate_e'
windows=['w15_19','w13_17']
summary=[]
evidence={}
for window in windows:
    results=root/window/'results_v1'
    seal=json.loads((results/'seal.json').read_text())
    coverage=json.loads((results/'coverage.json').read_text())
    verification=json.loads((results/'score_verification.json').read_text())
    runtime=json.loads((root/window/'attempt01/runtime_audit.json').read_text())
    assert seal['rows']==coverage['unique_pairs']==verification['unique_pairs']==38574
    assert coverage['missing_pairs']==coverage['invalid_records']==0
    assert not coverage['identical_duplicates']
    assert runtime['worker_summaries']==64 and runtime['worker_statuses']=={'COMPLETE':64}
    assert runtime['worker_oom_count']==0
    for r in csv.DictReader((results/'scores/summary.csv').open()):
        summary.append(dict(window=window,**r))
    evidence[window]=dict(coverage=coverage,seal=seal,score_verification=verification,
                         report=str(out/window/'REPORT.md'))
golds=[json.loads((root/w/'results_v1/gold_mapping.json').read_text()) for w in windows]
assert golds[0]==golds[1]
with (out/'two_window_summary.csv').open('x',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
packet=dict(event='GATE_E_FINAL_AUDIT',result='AUDIT_REQUESTED',phase='13-2',
    executor='01a1e770-1fbf-7452-9325-636ddff46680',planning='01a1e477-3590-7042-ae01-13cb36a554ea',
    jobs={'w15_19':4504902,'w13_17':4504996},total_unique_window_pairs=77148,
    same_formal_gold_mapping=True,inference_resubmissions=0,windows=evidence,
    terminal_at=datetime.now(timezone.utc).isoformat())
with (root/'GATE_E_FINAL_AUDIT.json').open('x') as f:
    json.dump(packet,f,ensure_ascii=False,indent=2)
text=f'''# GATE_E_FINAL_AUDIT — Phase 13-2

Result: AUDIT_REQUESTED。请求规划线程验收；执行线程不裁决PASS。
Executor: {packet['executor']}；Planning: {packet['planning']}。

## 完成交付

- [15,19) / job4504902 / page5089341 / 16A100：38574唯一pairs，18组各2143；报告 `{out}/w15_19/REPORT.md`。
- [13,17) / job4504996 / page5089437 / 16H20：38574唯一pairs，18组各2143；报告 `{out}/w13_17/REPORT.md`。
- 合计77148 window/config/identity配对，无缺失、重复或无效记录。各窗64worker完成，OOM0；两任务COMPLETED经独立API回查，两个observer均收到ACK并退出。未因状态重提任务。
- 两窗独立完成匿名语义复核、预测封存、gold关联评分与保存CSV独立回算。相同正式成员gold映射一致；第二窗先完成即独立报告，不等待第一窗。
- 汇总仅拼接已有324条summary记录：`{out}/two_window_summary.csv`，未重新评分或重推理。

## 冻结科学与限制

Qwen3.5-4B原OSS副本；native linear+SDPA、BF16、batch1、greedy、8192新token、thinking=false；每窗18组与2143正式成员不变。MMLU-Pro1203、GPQA428、LogiQA256、BBH四任务各64。MMLU/GPQA exact_final_line_v1，LogiQA/BBH semantic_final_choice_v1，C/W/U固定全题分母。

用户预指定探索性窗口，不称selector选中；Gate D ABSTAIN不变。主要分析族fixed_t0；谱方法对同K Loop、Loop对Native，描述性比较，不新增显著性family或事后确认性最优配置。两窗卡型不同，硬件混杂不允许纯窗口因果归因或墙时速度推断。原模型revision仍未独立核实；不把平台COMPLETED当成计费/释放审计证明。

## 工程与证据

代码：第一窗56a4737180d63d97507055af93cf48c0f3ee1efc，第二窗2f9b25b55ab6dbb03342ee855b6112c65c86dfe3（H20型号准入适配）；两窗实际Torch2.10.0+cu128/TF5.3.0，GPU各自真实短预检与长形态准入通过。各组同题input_ids一致、decode refits0、spectral bank释放。申请每窗16GPU，按同GPU实测packing4形成64个独立worker，不改变batch1或共享模型状态。

每窗 `results_v1/coverage.json`、`runtime_records_audit.json`、`seal.json`、`gold_join.json`、`score_verification.json`；`attempt01/runtime_audit.json`及`attempt01/readback/`。报告目录保留manifest、冻结解析源码、完整逐题/汇总CSV及封存预测、匿名复核决定。

验证命令：各窗validate_readback.py、audit_runtime_records.py、seal_reviews.py、score_window.py、finalize_report.py均完成exit0；finalize_gate_audit.py只读取保存结果。未做新的GPU推理、重评分历史模型、push、SSH/HPC、旧资产清理或跨Gate动作；既有dirty工作区保留。

状态查询期间曾发生URLError，按原授权恢复本地observer；任务本身未重提。第一窗和第二窗原始产物均保留。该attempt历史不代表科学参数改变。

下一步由规划线程执行一次轻量验收与阶段综合审计。无待执行GPU任务或新增实验提案。
'''
(root/'GATE_E_FINAL_AUDIT.md').write_text(text)
(out/'GATE_E_FINAL_AUDIT.md').write_text(text)
print(json.dumps(dict(total_pairs=77148,summary_rows=len(summary),audit=str(root/'GATE_E_FINAL_AUDIT.md'))))
