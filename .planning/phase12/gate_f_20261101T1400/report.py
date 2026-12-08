"""Build a compact presentation report from small summaries, no outcome selection."""
import json
from pathlib import Path

P=Path(__file__).resolve().parent
out=P.parents[3]/'资产/报告/phase12/gate_f_20261101T1400'
pure=json.loads((out/'pure/summary.json').read_text())
code=json.loads((P/'code_summary_attempt1.json').read_text()) if (P/'code_summary_attempt1.json').exists() else None
groups=pure['groups']+(code['groups'] if code else [])
names={'native':'Native','loop_k2':'LoopK2','current_t_k2_l05':'C2','loop_k3':'LoopK3','fixed_t0_k3_l09':'F3'}
lines=['# LoopScope Phase12 五基准评分', '',
       '状态：'+('五基准计算已完成；AutoLogi / LiveCodeBench有31条冻结规则下未决工程记录，主accuracy保留null，待规划验收交付范围。' if code else '三基准已完成；AutoLogi / LiveCodeBench 云端隔离评分中。'),'',
       'Qwen3-4B-Instruct-2507；用户指定 Auto/Super 各1000题子集。AIME30题×8次独立响应，每组240，报告均值accuracy，非pass@8或投票。所有格式失败均留完整分母。', '',
       'C=有效正确，W=有效错误（含格式失败），I=未决invalid。逐组满足C+W+I=N。I>0时主accuracy=null/incomplete；[C/N,(C+I)/N]仅为完整分母上的数学不确定性范围，不是另一个实测accuracy。', '',
       '| 基准 | 组 | N | C | W | I | 主accuracy | 数学范围 | 相对Native（pp） |',
       '|---|---|---:|---:|---:|---:|---:|---:|---:|']
for row in groups:
    invalid=sum(n for status,n in row['extraction_statuses'].items() if status!='ok')
    accuracy='null / incomplete' if row['accuracy_percent'] is None else f"{row['accuracy_percent']:.2f}%"
    delta='—' if row['delta_vs_native_pp'] is None else f"{row['delta_vs_native_pp']:+.2f}"
    n=row['planned_n'];c=row['correct_n'];i=row['environment_or_missing_n'];w=row['scored_n']-c
    assert c+w+i==n
    bounds=f"[{100*c/n:.2f}%, {100*(c+i)/n:.2f}%]" if i else '—'
    lines.append(f"| {row['benchmark']} | {names[row['cell_key']]} | {n} | {c} | {w} | {i} | {accuracy} | {bounds} | {delta} |")
lines+=['','SuperGPQA 作者对照（与冻结主口径并列，不能替换主结果）：','',
        '| 组 | correct/N | accuracy |','|---|---:|---:|']
for row in pure['groups']:
    if row['benchmark']=='supergpqa':
        lines.append(f"| {names[row['cell_key']]} | {row['author_control_correct_n']}/{row['planned_n']} | {row['author_control_accuracy_percent']:.2f}% |")
lines+=['','错误分布：','', '| 基准 | 组 | 原因及数量 |','|---|---|---|']
for row in groups:
    reasons={k:v for k,v in row['score_reasons'].items() if k!='passed'}
    if row['benchmark'] in ('aime2025','supergpqa'):
        reasons={'比较后错误':row['planned_n']-row['correct_n']-row['score_statuses'].get('EXTRACTION_FAILURE',0),
                 **{k:v for k,v in row['extraction_statuses'].items() if k!='ok'}}
    lines.append(f"| {row['benchmark']} | {names[row['cell_key']]} | "+'；'.join(f'{k}={v}' for k,v in reasons.items())+' |')
lines+=['','三套本地评分共11200条，工程异常0。Super主口径的冲突答案拒绝与作者fallback差异由C盲封存，评分阶段未改parser。Zebra以完整网格正确率为主，cell正确率仅作辅助。',
        '', '云端5835条均已尝试，5804有效、31未决。真实namespace隔离probe通过。平台任务最终FAILED，原因是评分入口对incomplete结果按约定返回3；这不能称为5835条都未执行或整个部署失败。所有5804有效评分保留在原云文件，未重新运行。',
        '', '31条未决分三类：Auto原生verifier缺失函数20条（cn/685和cn/726、728、730，各五组）；Auto候选触发原生IndexError/TypeError共8条；LCB作者runner捕获IndexError共3条。不能把31条全部归为源数据缺陷，也不能把candidate-triggered异常在本冻结规则下直接改为模型错误。',
        '', 'LCB三条均为functional题（maxCollectedFruits、answerString、countGoodArrays），仅ClassDef或无print符合接口，不能解释为stdin输出缺失。已记录异常类型及作者check_correctness存在未防空metadata_list[0]路径；未保存内部堆栈，具体触发根因未确证。未执行候选或private数据进行额外诊断。',
        '', '依planning同Gate决定：保持冻结invalid；不转0、不修原生verifier/runner、不增error-as-zero口径、不重提5835；不删除分母。小型证据见invalid_diagnostics.json及INVALID_EVIDENCE.md。',
        '','没有跨基准池化accuracy，没有新增事后显著性检验。当前差值仅为本固定面板观察值，不代表统计显著性。', '',
        '本地来源：已存在C封存文件和A oss_readback/scoring；无重新下载/推理/提取。云端Auto/LCB明细仅保留在：',
        '`oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/gate_f/subset_20261101T1400/code/`', '',
        '云任务：5012158 / job4439971，CPU-8单节点四并发，B linux_namespace_v1 隔离。三套本地逐条结果为pure/scored.jsonl；combined_summary.json保留25组C/W/I、错误计数与Zebra辅助cell指标。所有云端逐条评分继续留云，仅回传summary、probe和31条错误投影。']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(out/'REPORT.md')
