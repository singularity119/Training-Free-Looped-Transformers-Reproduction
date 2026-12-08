# -*- coding: utf-8 -*-
import json, csv, random
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone
from extract import ROOT, RUN, read, write

def now(): return datetime.now(timezone.utc).isoformat()
def save(p,x):
    with p.open('x') as f: json.dump(x,f,ensure_ascii=False,indent=2)
def csvout(p,rows):
    with p.open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)

def main():
    seal=json.loads((ROOT/'seal.json').read_text())
    predictions=read(ROOT/'predictions_sealed.jsonl')
    assert len(predictions)==len({(x['group'],x['identity']) for x in predictions})==8064
    assert all(x['source'] in ['automatic','manual_review'] for x in predictions)
    gold_access=now(); assert seal['sealed_at']<gold_access
    repo=ROOT.parents[3]
    goldpath=repo.parent/'资产/报告/phase11/gate-d13-gpqa-output-review-20261022T110000/sealed/D11-gold.jsonl'
    gold=read(goldpath); panel=read(RUN/'terminal_readback/output/inputs/panel.jsonl')
    poolpath=repo.parent/'资产/数据/phase13/gate_c/restored_20261102/instruct-pool.json'
    pool=json.loads(poolpath.read_text())['rows'];poolmap={x['identity']:x for x in pool}
    assert len(gold)==len(panel)==448
    gm={x['identity']:x for x in gold}; pm={x['identity']:x for x in panel}
    assert len(gm)==len(pm)==448 and set(gm)==set(pm)
    rng=random.Random(20261008)
    for p in sorted(panel,key=lambda x:x['source_index']):
        order=list(range(4));rng.shuffle(order);g=gm[p['identity']]
        assert g['option_source_indices']==order
        assert p['displayed_choice_indices']==list(range(4))
        original=poolmap[p['identity']]
        assert p['choices']==original['choices'] and p['question']==original['question']
        assert p['source_index']==original['source_index'] and p['choice_labels']==original['choice_labels']==list('ABCD')
        assert g['gold_letter']=='ABCD'[order.index(0)]
        assert p['source_index']==int(p['identity'].rsplit(':',1)[1])
    rows=[]
    for x in predictions:
        p=pm[x['identity']]; assert x['choices']==p['choices'] and x['source_index']==p['source_index']
        letter=gm[x['identity']]['gold_letter']
        state='U' if x['predicted_letter'] is None else 'C' if x['predicted_letter']==letter else 'W'
        rows.append(dict(x,gold_letter=letter,outcome=state))
    groups=json.loads((RUN/'plan_manifest.json').read_text())['groups']; summaries=[]
    for g in groups:
        z=[x for x in rows if x['group']==g['group_id']]
        assert len(z)==448 and {x['identity'] for x in z}==set(pm)
        c=Counter(x['outcome'] for x in z)
        summaries.append(dict(group=g['group_id'],N=448,C=c['C'],W=c['W'],U=c['U'],ACC_percent=100*c['C']/448,lower_percent=100*c['C']/448,upper_percent=100*(c['C']+c['U'])/448,truncated=sum(x['truncated'] for x in z),automatic=sum(x['source']=='automatic' for x in z),manual_answer=sum(x['source']=='manual_review' and x['predicted_letter'] is not None for x in z),automatic_only_C=sum(x['source']=='automatic' and x['outcome']=='C' for x in z)))
    sm={x['group']:x for x in summaries}
    for s,g in zip(summaries,groups):
        s['delta_native_pp']=100*(s['C']-sm['Native']['C'])/448
        s['matched_loop']=None if g['k'] is None else 'LoopK'+str(g['k'])
        s['delta_matched_loop_pp']=None if g['k'] is None else 100*(s['C']-sm[s['matched_loop']]['C'])/448
    comparisons=[(g['group_id'],'LoopK'+str(g['k'])) for g in groups if g['policy'] not in ['native','loop']]
    comparisons += [('LoopK2','Native'),('LoopK3','Native'),('A','C2'),('B','C2'),('B','B-MN'),('B-MN','C2')]
    lookup={(x['group'],x['identity']):x['outcome'] for x in rows}; paired=[]; matrices=[]
    for t,r in comparisons:
        mat=Counter((lookup[t,i],lookup[r,i]) for i in pm)
        gain=mat['C','W']+mat['C','U'];loss=mat['W','C']+mat['U','C']
        assert gain-loss==sm[t]['C']-sm[r]['C'] and sum(mat.values())==448
        paired.append(dict(target=t,reference=r,N=448,gain=gain,loss=loss,net=gain-loss,delta_pp=100*(gain-loss)/448))
        matrices.extend(dict(target=t,reference=r,target_state=a,reference_state=b,count=mat[a,b]) for a in 'CWU' for b in 'CWU')
    resultdir=ROOT/'scoring_r2';resultdir.mkdir(exist_ok=False)
    out=repo.parent/'资产/报告/phase13/gpqa_retest_score_20261108_gate_g_r2';out.mkdir(parents=True,exist_ok=False)
    write(resultdir/'scored_rows.jsonl',rows);write(out/'predictions_sealed.jsonl',predictions)
    csvout(out/'per_question.csv',rows);csvout(out/'summary.csv',summaries);csvout(out/'paired.csv',paired);csvout(out/'paired_3x3.csv',matrices)
    save(resultdir/'summary.json',summaries);save(resultdir/'paired.json',paired)
    save(resultdir/'gold_join.json',dict(successful_join_started_at=gold_access,sealed_at=seal['sealed_at'],first_gold_read_note='First read occurred in the earlier failed verifier invocation, strictly after seal and before this successful join. Its exact timestamp was not persisted; tool execution order records the boundary.',gold_path=str(goldpath),original_pool_path=str(poolpath),identities=448,shuffle_seed=20261008,full_order_replayed=True,actual_choices_checked=8064,displayed_indices_semantics='indices into already shuffled pool choices, not original source permutation'))
    # Independent aggregation of the saved per-question CSV, no parser re-execution.
    with (out/'per_question.csv').open() as f: independent=list(csv.DictReader(f))
    checks={g['group_id']:Counter(x['outcome'] for x in independent if x['group']==g['group_id']) for g in groups}
    for s in summaries: assert all(s[k]==checks[s['group']][k] for k in 'CWU') and s['C']+s['W']+s['U']==448
    for p in paired:
        a={x['identity']:x['outcome'] for x in independent if x['group']==p['target']}
        b={x['identity']:x['outcome'] for x in independent if x['group']==p['reference']}
        assert sum(a[i]=='C' and b[i]!='C' for i in a)==p['gain']
        assert sum(a[i]!='C' and b[i]=='C' for i in a)==p['loss']
    save(resultdir/'verification.json',dict(time=now(),unique_pairs=8064,groups=18,identities_per_group=448,truncated=sum(x['truncated'] for x in rows),prediction_seal_before_gold=True,independent_csv_recount=True,paired_identities_checked=True,raw_opened_read_only=True,no_new_inference=True))
    lines=['# GPQA Main448：本次18组评分','','本报告仅使用 formal4 新 prompt 的8,064条输出，统一按明确最终选择 v1 评分。每组固定448题，未决U保留分母。交付规划验收。','','|组|N|C|W|U|ACC|未决界限|截断|相对Native pp|相对匹配Loop pp|','|---|---:|---:|---:|---:|---:|---|---:|---:|---:|']
    for s in summaries:
        dl='—' if s['delta_matched_loop_pp'] is None else f"{s['delta_matched_loop_pp']:+.2f}"
        lines.append(f"|{s['group']}|448|{s['C']}|{s['W']}|{s['U']}|{s['ACC_percent']:.2f}%|[{s['lower_percent']:.2f}%, {s['upper_percent']:.2f}%]|{s['truncated']}|{s['delta_native_pp']:+.2f}|{dl}|")
    lines+=['','ACC=C/448；未决界限不是置信区间。U不等于确定错误，也不属于基础设施无效。K2干预对LoopK2，K3干预对LoopK3；普通Loop自身该列为0。','','## 配对比较','','gain=target正确而reference错误或未决；loss反之。以下均为同448题的描述性差异，未做显著性检验。','','|target−reference|gain|loss|净题数|差值pp|','|---|---:|---:|---:|---:|']
    for p in paired: lines.append(f"|{p['target']}−{p['reference']}|{p['gain']}|{p['loss']}|{p['net']:+d}|{p['delta_pp']:+.2f}|")
    lines+=['','完整3×3状态转移见 paired_3x3.csv：行是target C/W/U，列是reference C/W/U。','','## 提取来源与限制','','自动安全提取与无gold人工复核分开保存。人工视图遮蔽group、identity和gold，只显示实际选项、输出及截断标志；先读末段，必要时回读全文。未声称逐字人工审阅全部8,064条。所有预测封存后才关联gold；历史gold/结果已由他人查看，本分析不是新抽样独立盲实验。','','|组|自动预测|人工恢复答案|最终U|仅自动C/448|','|---|---:|---:|---:|---:|']
    for s in summaries:lines.append(f"|{s['group']}|{s['automatic']}|{s['manual_answer']}|{s['U']}|{s['automatic_only_C']}/448|")
    lines+=['','462条截断全部保留；截断前有完整且未撤回最终承诺可以接受，未完成/冲突保持U。仅自动列将人工判定视作U，分母仍448，是来源敏感性，不是第二套主成绩。','','模型Qwen3-4B-Instruct-2507仍为UNVERIFIED_OSS_COPY；本轮环境cu121/Torch2.3.1/Transformers4.51.3。结果只描述本面板，不称显著优于或独立泛化证据。未重评旧prompt，未新增推理、GPU、云任务或外部模型调用。','','## 文件与验证','','- per_question.csv：8,064逐题预测、gold、C/W/U、支持原文/位置、来源及原raw路径。','- predictions_sealed.jsonl：gold读取前的完整预测副本。','- summary.csv、paired.csv、paired_3x3.csv：18组主表与完整配对统计。',f'- 规则、复核记录、封存时间、gold关联与独立复算证据：[证据目录]({ROOT})。','','核验8,064唯一pair、18组同448身份、原shuffle20261008全448回放与实际选项、预测先封存后gold、C/W/U与gain−loss恒等式；从交付CSV独立复算一致。原raw、旧预测/报告及protected runtime未改。']
    lines+=['','这里的“人工复核”指执行agent与三个限定子任务进行的逐条语义审阅，区别于正则自动提取；不是外部人类标注。复核只识别模型已表达的选择，不另行解题。']
    with (out/'REPORT.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    print(json.dumps(summaries,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
