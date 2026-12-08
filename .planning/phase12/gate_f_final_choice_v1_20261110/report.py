"""Close 25 groups and publish a readable comparison from sealed evidence."""
from collections import Counter
import json
from prepare import RUN, SOURCE, BENCHMARK_N, key, put, read_rows, write_json
from score import old_value, unique, CODE, PURE


ASSETS=RUN.parents[3]/'资产/报告/phase12'
OUT=ASSETS/'gate_f_final_choice_v1_20261110'
CELLS={'native':'Native','loop_k2':'LoopK2','current_t_k2_l05':'C2','loop_k3':'LoopK3','fixed_t0_k3_l09':'F3'}
NAMES={'autologi':'AutoLogi','aime2025':'AIME','zebralogic':'ZebraLogic','livecodebench':'LiveCodeBench','supergpqa':'SuperGPQA'}


def stats(row,prefix):
    n=row['N']
    counts={state:row.get(f'{prefix}_{state}',0) for state in 'CWUI'}
    assert sum(counts.values())==n
    c,u,i=(counts[x] for x in 'CUI')
    return {**counts,'N':n,'parsed':row[f'{prefix}_parsed'],'accuracy':100*c/n if i==0 else None,
            'low':100*c/n,'high':100*(c+u+i)/n,'upper_u_only':100*(c+u)/n}


def diff(target,reference):
    return {'delta_pp':target['accuracy']-reference['accuracy'] if target['accuracy'] is not None and reference['accuracy'] is not None else None,
            'low_pp':target['low']-reference['high'],'high_pp':target['high']-reference['low']}


def i_only_diff(target,reference):
    return {'low_pp':target['low']-100*(reference['C']+reference['I'])/reference['N'],
            'high_pp':100*(target['C']+target['I'])/target['N']-reference['low']}


def acc(view):
    return f"{view['accuracy']:.2f}%" if view['accuracy'] is not None else 'null'


def band(low,high,percent=False):
    suffix='%' if percent else ''
    return f'[{low:.2f}{suffix}, {high:.2f}{suffix}]'


def delta(d):
    value=d['delta_pp']
    return f'{value:+.2f}' if value is not None else 'null'


def historical(row):
    n,c,w,i=(row[k] for k in 'NCWI')
    assert c+w+i==n
    return {'N':n,'C':c,'W':w,'U':0,'I':i,'parsed':row['extraction_statuses'].get('ok',0),
            'accuracy':row['accuracy_percent'],'low':100*c/n,'high':100*(c+i)/n,'upper_u_only':100*c/n}


def main():
    pure=json.loads((RUN/'pure/summary.json').read_text())
    old=json.loads((ASSETS/'gate_f_20261101T1400/combined_summary.json').read_text())
    original=unique(old['groups'],lambda r:(r['benchmark'],r['cell_key']))
    rows=unique(pure['groups'],lambda r:(r['benchmark'],r['cell_key']))
    assert len(original)==25 and set(rows)=={k for k in original if k[0] in PURE}
    predictions=unique((r for r in read_rows(RUN/'predictions_sealed.jsonl') if r['benchmark'] in PURE),key)
    assert len(predictions)==11200
    changes=unique(read_rows(RUN/'pure/changes.jsonl'),key)
    assert set(changes)<=set(predictions)
    expected_change_count=sum(r['changed_from_old'] for r in rows.values())
    assert sum(r['changed_from_old'] for r in changes.values())==expected_change_count
    reviewed=sum(r['reviewed'] for r in predictions.values())
    review_amendments=sum(r['automatic']!=r['prediction'] for r in predictions.values())
    assert reviewed==14 and review_amendments==3
    groups=[]
    for benchmark,n in BENCHMARK_N.items():
        old_baseline=historical(original[benchmark,'native'])
        for cell in CELLS:
            old_view=historical(original[benchmark,cell])
            if benchmark in CODE:
                assert old_view['N']==n
                old_delta=diff(old_view,old_baseline)
                groups.append({'benchmark':benchmark,'cell_key':cell,'source':'accepted_historical_reuse','v1_applied':False,
                               'old':old_view,'automatic':None,'final':old_view,'old_vs_native':old_delta,
                               'vs_native':old_delta,'vs_native_I_only':old_delta,'vs_old':None,'review_effect':None,
                               'changed_from_old':0,'changed_by_review':0,'rescored_distinct_payloads':0})
                continue
            baseline=rows[benchmark,'native']
            row=rows[benchmark,cell]
            assert row['N']==n
            old_row=original[benchmark,cell]
            views={view:stats(row,view) for view in ('old','automatic','final')}
            assert all(views['old'][k]==old_row[k] for k in 'NCWI')
            groups.append({'benchmark':benchmark,'cell_key':cell,'source':'posthoc_v1_rescore','v1_applied':True,**views,
                           'old_vs_native':diff(views['old'],stats(baseline,'old')),
                           'automatic_vs_native':diff(views['automatic'],stats(baseline,'automatic')),
                           'vs_native':diff(views['final'],stats(baseline,'final')),
                           'vs_native_I_only':i_only_diff(views['final'],stats(baseline,'final')),
                           'vs_old':diff(views['final'],views['old']),
                           'review_effect':diff(views['final'],views['automatic']),
                           'changed_from_old':row['changed_from_old'],'changed_by_review':row['changed_by_review'],
                           'rescored_distinct_payloads':row['rescored_distinct_payloads'],
                           'scoring_counts':row})
    assert sum(r['old']['I'] for r in groups)==31
    assert sum(r['final']['I'] for r in groups)==31
    assert sum(r['final']['N'] for r in groups)==17035 and sum(r['changed_by_review'] for r in groups)==3
    OUT.mkdir(exist_ok=False)
    by_line={predictions[k]['source_line']:(k,r) for k,r in changes.items()}
    assert len(by_line)==len(changes)
    transitions=Counter()
    correction_count=0
    with (OUT/'逐条更正.jsonl').open('x') as stream:
        for number,source in enumerate(read_rows(SOURCE/'raw_and_extractions.jsonl'),1):
            entry=by_line.get(number)
            if not entry:
                continue
            k,result=entry
            row=predictions[k]
            assert key(source)==k
            previous=old_value(row['benchmark'],source['extraction'])
            assert (previous!=row['prediction'])==result['changed_from_old']
            a,z=row['support_start'],row['support_end']
            raw=source['raw_record']['raw_completion']
            assert 0<=a<=z<=len(raw)
            transitions[(row['benchmark'],result['old_state'],result['final']['state'])]+=1
            put(stream,{**row,'old_prediction':previous,'old_extraction_status':source['extraction']['extraction_status'],
                        'raw_source':str(SOURCE/'raw_and_extractions.jsonl'),'support_text':raw[a:z],
                        'scoring_transition':result})
            correction_count+=1
    assert correction_count==len(changes)
    final_i=sum(r['final']['I'] for r in groups)
    final_u=sum(r['final']['U'] for r in groups)
    total_changes=sum(r['changed_from_old'] for r in groups)
    report={
        'analysis_type':'posthoc_rescore_with_historical_code_reuse','N':17035,'U':final_u,'I':final_i,'old_I_retained':31,
        'new_I':0,'complete':False,'computation_complete':True,'v1_rescored_n':11200,'historically_reused_n':5835,
        'prediction_changes':total_changes,'reviewed':reviewed,'review_amendments':review_amendments,'correction_rows':correction_count,
        'superseded_code_attempts':[{'task':5051763,'job':4473864,'status':'FAILED_BEFORE_CANDIDATE_EXECUTION'},
                                    {'task':5051794,'job':4473894,'status':'CONTINUE_AT_USER_DIRECTION','included_in_report':False}],
        'groups':groups,
        'changes_and_invalid_transitions':[{'benchmark':b,'old':old,'final':new,'n':n} for (b,old,new),n in sorted(transitions.items())],
        'primary_accuracy_percent':'100*C/N when I=0; null otherwise',
        'mathematical_bounds_percent':'[100*C/N,100*(C+U+I)/N]'}
    write_json(OUT/'summary.json',report)
    lines=['# LoopScope Phase 12 三套最终选择 v1 重评与两套历史复用','',
           '同一 Qwen3-4B-Instruct-2507 固定面板。AIME、ZebraLogic、SuperGPQA 的 11,200 条旧输出按 v1 事后重评。AutoLogi 与 LiveCodeBench 的 5,835 条沿用此前验收的检出、判分和数学界。', '',
           f'三套重评覆盖 15 组。助手在遮蔽组别、目标与旧判分的视图复核 {reviewed} 条，其中 {review_amendments} 条调整自动预测。三套合计 {total_changes} 条预测与旧检出不同。历史聚合结果已知，本轮预测封存后才关联判分。', '',
           f'三套重评有 {final_u} 条语义未决 U。历史复用保留原 {final_i} 条评分异常 I。每组均满足 C+W+U+I=N。检出数包含明确预测但无法有效评分的 I。复用行的 U=0 代表历史合同未设置这类单独计数。', '',
           '三套 v1 重评的四个 loop 组点估计均低于 Native。SuperGPQA 的 LoopK3 从旧 +0.20 pp 变为 −0.70 pp。计入完整数学界，20 项比较中 16 项仍严格为负，AIME LoopK2 的上界为 0，AIME LoopK3、SuperGPQA LoopK3 与 F3 的界跨 0。历史 31 条 I 单独考察时均无法翻转代码基准的方向。', '',
           '确定正确为 C，确定错误为 W。无 I 时主准确率为 C/N，U 留在分母。有 I 时主准确率为空。数学界为 [C/N, (C+U+I)/N]，反映未决项可能怎样改变方向。AIME 以30题各8次响应的均值计。', '',
           '| 基准 | 组 | 口径 | N | 本表 C / W / U / I | 检出 | 旧 C / W / I | 旧检出 | 旧主准确率 | 本表主准确率 | 本表数学界 | v1−旧 pp | v1−旧数学界 pp |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in groups:
        v,o=row['final'],row['old'];d=row['vs_old']
        method='v1 重评' if row['v1_applied'] else '历史复用'
        diff_fields=f"{delta(d)} | {band(d['low_pp'],d['high_pp'])}" if d else '— | —'
        lines.append(f"| {NAMES[row['benchmark']]} | {CELLS[row['cell_key']]} | {method} | {v['N']} | {v['C']} / {v['W']} / {v['U']} / {v['I']} | {v['parsed']} | {o['C']} / {o['W']} / {o['I']} | {o['parsed']} | {acc(o)} | {acc(v)} | {band(v['low'],v['high'],True)} | {diff_fields} |")
    lines+=['','## 相对 Native 的变化','',
            '仅 I 的界把 U 固定为未判对，用来观察评分异常本身能否改变方向。U+I 的界同时允许两类记录取全错到全对。', '',
            '| 基准 | loop 组 | 口径 | 旧严格差值 pp | 旧数学界 pp | 本表差值 pp | 本表仅 I 数学界 pp | 本表 U+I 数学界 pp |',
            '|---|---|---|---:|---:|---:|---:|---:|']
    for row in groups:
        if row['cell_key']=='native':continue
        old_delta=row['old_vs_native'];new_delta=row['vs_native'];i_delta=row['vs_native_I_only']
        method='v1 重评' if row['v1_applied'] else '历史复用'
        lines.append(f"| {NAMES[row['benchmark']]} | {CELLS[row['cell_key']]} | {method} | {delta(old_delta)} | {band(old_delta['low_pp'],old_delta['high_pp'])} | {delta(new_delta)} | {band(i_delta['low_pp'],i_delta['high_pp'])} | {band(new_delta['low_pp'],new_delta['high_pp'])} |")
    lines+=['','## 纯自动与语义复核','',
            '纯自动和复核版使用相同完整分母。下面只列有预测调整的组，其他组的两种视图相同。', '',
            '| 基准 | 组 | 调整条数 | 自动 C / W / U / I | 复核版 C / W / U / I |',
            '|---|---|---:|---:|---:|']
    for row in groups:
        if not row['changed_by_review']:continue
        a,v=row['automatic'],row['final']
        state=lambda r:' / '.join(str(r[k]) for k in 'CWUI')
        lines.append(f"| {NAMES[row['benchmark']]} | {CELLS[row['cell_key']]} | {row['changed_by_review']} | {state(a)} | {state(v)} |")
    lines+=['','## 证据与解释范围','',
            '逐条更正只覆盖 AIME、ZebraLogic、SuperGPQA，记录旧预测、新预测、纯自动预测、原文位置、选择理由和计分迁移。Zebra 沿用原全网格匹配，AIME 沿用原合法整数精确匹配，SuperGPQA 按实际展示顺序映射选项。', '',
            '范围修正前已完成包含代码类题的盲检出，并提交 CPU 任务 5051763。任务因隔离 probe 所在节点缺少 procfs 的 NoNewPrivs 字段退出，退出前未执行候选。重试 5051794 在范围修正到达前受理，用户随后指示让该任务继续。主表采用历史验收结果，代码类的本轮检出和任务结果均不纳入主表。', '',
            '历史复用的 31 条 I 包括原验证器缺函数 20 条、候选触发原生异常 8 条、作者 runner 异常 3 条。它们在两个基准原有数学界内均无法翻转相对 Native 的方向。', '',
            '两侧数学差值界由处理组下界减 Native 上界、处理组上界减 Native 下界得到。此处采用完整分母和保守边界。跨基准各自解释，数学界描述未决条目影响。', '',
            '原严格报告保留。辅助脚本和被范围修正排除的执行证据位于本轮 Gate F 目录。']
    with (OUT/'REPORT.md').open('x') as stream:
        stream.write('\n'.join(lines)+'\n')
    print(json.dumps({'N':17035,'U':final_u,'I':final_i,'correction_rows':correction_count,'report':str(OUT/'REPORT.md')},ensure_ascii=False))


if __name__=='__main__':
    main()
