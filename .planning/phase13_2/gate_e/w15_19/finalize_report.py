import csv
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

root = Path(__file__).parent
repo = root.parents[3]
result = root/'results_v1'
with (result/'scores/per_question.csv').open() as f:
    rows=list(csv.DictReader(f))
with (result/'scores/summary.csv').open() as f:
    summary=list(csv.DictReader(f))
assert len(rows)==len({(r['config_name'],r['identity']) for r in rows})==38574
bygroup={}
for r in rows:
    bygroup.setdefault(r['config_name'],[]).append(r)
assert len(bygroup)==18 and {len(v) for v in bygroup.values()}=={2143}
expected={'mmlu_pro':1203,'gpqa_main':428,'logiqa2':256,'bbh':256}
for name,group in bygroup.items():
    assert Counter(r['benchmark'] for r in group)==expected
    assert set(Counter(r['task'] for r in group if r['benchmark']=='bbh').values())=={64}
lookup={(r['config_name'],r['scope']):r for r in summary}
manifest=json.loads((root.parent/'freeze_v1/manifest.json').read_text())
configurations=next(w['configurations'] for w in manifest['windows'] if w['name']=='w15_19')
config_by_name={c['name']:c for c in configurations}
for s in summary:
    scope=s['scope']
    chosen=[r for r in bygroup[s['config_name']] if scope=='overall_micro' or r['benchmark']==scope or r['task']==scope]
    counts=Counter(r['outcome'] for r in chosen)
    assert int(s['n'])==len(chosen)
    assert all(int(s[k])==counts[k] for k in ['C','W','U'])
    assert abs(float(s['accuracy'])-100*counts['C']/len(chosen))<1e-10
    assert abs(float(s['delta_native_pp'])-(float(s['accuracy'])-float(lookup['Native',scope]['accuracy'])))<1e-10
    k=config_by_name[s['config_name']]['k']
    if k:
        assert abs(float(s['delta_same_K_loop_pp'])-(float(s['accuracy'])-float(lookup[f'LoopK{k}',scope]['accuracy'])))<1e-10
verification=dict(status='SAVED_CSV_RECOUNT_VALIDATED',unique_pairs=len(rows),configurations=len(bygroup),
                  per_benchmark_denominators=expected,BBH_subtask_denominator=64,
                  summary_rows=len(summary),verified_at=datetime.now(timezone.utc).isoformat())
with (result/'score_verification.json').open('x') as f:
    json.dump(verification,f,indent=2)
out=repo.parent/'资产/报告/phase13_2/gate_e/w15_19'
out.mkdir(parents=True,exist_ok=False)
for name in ['per_question.csv','per_question.jsonl','summary.csv','summary.jsonl']:
    shutil.copy2(result/'scores'/name,out/name)
for name in ['coverage.json','runtime_records_audit.json','seal.json','gold_join.json','score_verification.json','predictions_sealed.jsonl','review_decisions.json']:
    shutil.copy2(result/name,out/name)
shutil.copy2(root.parent/'freeze_v1/manifest.json',out/'manifest.json')
shutil.copy2(root/'attempt01/runtime_audit.json',out/'runtime_audit.json')
shutil.copy2(repo/'src/tflt/loopscope/phase13_2/evaluation_scoring.py',out/'frozen_parser.py')
coverage=json.loads((result/'coverage.json').read_text())
lines=['# Phase 13-2 Gate E：[15,19) A100 单窗口结果','',
       'Qwen3.5-4B，用户预指定探索性窗口，0-based blocks 15–18。该窗口不是 selector 的正式选择；Gate D 的 ABSTAIN 结论保持。',
       '', '## 完整性与运行证据','',
       '- 灵境 job 4504902 / 任务页 5089341，独立 API 回查 COMPLETED；两个节点 WORKERS_COMPLETE/exit 0。',
       '- 申请16 A100，实际64个独立batch1 worker，每卡packing4；64/64 worker完成，运行时均为NVIDIA A100。',
       '- 18组 × 2143题 = 38574唯一配对；缺失、重复、无效记录均0。准入及正式worker记录OOM0。',
       '- A100自身短预检覆盖两窗38条路径、题间清理精确；长资源准入ADMITTED。全量各组同题input_ids一致，谱decode重新拟合0，bank释放通过。',
       f"- 原始输出8192新token预算，共{coverage['truncated']}条截断；不因截断或解析失败重新推理。",
       '- Torch2.10.0+cu128 / Transformers5.3.0 / CUDA12.8 / BF16 / native linear + SDPA；实际包commit 56a4737180d63d97507055af93cf48c0f3ee1efc。',
       '', '## 解析与评分','',
       f'MMLU-Pro和GPQA采用exact_final_line_v1（冻结源码名strict_B_terminal_v1）：仅rstrip后末行精确匹配Final answer: (X)，无语义回退。LogiQA与BBH采用semantic_final_choice_v1：保守自动提取后，{coverage["semantic_reviews"]}条不确定记录由受限agent在匿名、无gold视图逐条语义复核，并保存原文证据；这里不是外部人类标注。',
       '全部38574条预测先封存，再关联固定成员gold。C/W/U使用全部题目固定分母，U计入未判对；主准确率C/N。封存后未修改预测。交付CSV已独立回算覆盖、C/W/U、准确率和Native差值。',
       '', '## 各组准确率（%）','',
       '每组分母：MMLU-Pro1203、GPQA428、LogiQA256、BBH256。BBH四子任务各64，聚合等于四任务等权。总体微平均为全部2143题的C/N，不是四bench等权。',
       '', '|配置|MMLU-Pro|GPQA|LogiQA|BBH|总体微平均|','|---|---:|---:|---:|---:|---:|']
scopes=['mmlu_pro','gpqa_main','logiqa2','bbh','overall_micro']
for name in bygroup:
    lines.append('|'+name+'|'+'|'.join(f"{float(lookup[name,s]['accuracy']):.3f}" for s in scopes)+'|')
lines += ['', '## 配对解释与限制','',
          'C2=K2 current_t λ0.5，F3=K3 fixed_t0 λ0.9。主要分析族为fixed_t0；谱方法比较同K Loop，Loop比较Native。summary.csv包含每bench、BBH子任务、C/W/U、截断数及两类基线差值；per_question.csv包含逐题状态与正确性变化。',
          '本结果为冻结18组的描述性比较，未新增显著性检验，也不以事后最优配置作为确认性结论。另一窗[13,17)使用H20，因此两窗比较存在硬件混杂，不能把差异直接归因于窗口位置，或以墙时推断速度优势。',
          '模型来自指定OSS Qwen3.5-4B副本，来源revision未独立核实。平台COMPLETED不作为计费或资源释放审计证明。本报告不代表规划线程已裁决Gate PASS。',
          '', '## 证据','',f'- 原始回读：{root}/attempt01/readback/',
          f'- 工作证据：{result}/',
          '- manifest.json、frozen_parser.py：生成前冻结配置和实际解析实现。',
          '- predictions_sealed.jsonl、review_decisions.json、seal.json、gold_join.json：匿名复核、封存与gold访问顺序。',
          '- coverage.json、runtime_audit.json、runtime_records_audit.json、score_verification.json：覆盖、运行与保存结果复核。']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(str(out/'REPORT.md'))
