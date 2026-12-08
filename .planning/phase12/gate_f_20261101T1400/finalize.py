"""Finalize fixed-denominator incomplete scoring and compact diagnostic evidence."""
import ast
from collections import Counter
import json
from pathlib import Path
import subprocess

P=Path(__file__).resolve().parent
repo=P.parents[2]
out=P.parents[3]/'资产/报告/phase12/gate_f_20261101T1400'
assets=P.parents[3]/'资产/数据/phase12/gate_a_followup_20261027T045509Z/oss_readback/scoring'
pure=json.loads((out/'pure/summary.json').read_text())
code=json.loads((P/'code_summary_attempt1.json').read_text())
probe=json.loads((P/'isolation_probe_attempt1.json').read_text())
assert probe['isolation_verified'] is True
groups=[]
for row in pure['groups']+code['groups']:
    row=dict(row)
    n=row['planned_n'];c=row['correct_n'];i=row['environment_or_missing_n'];w=row['scored_n']-c
    assert c+w+i==n and (i==0)==row['complete']
    assert (row['accuracy_percent'] is None)==(i>0)
    row.update(N=n,C=c,W=w,I=i)
    if i:
        row['mathematical_uncertainty_percent']={'lower':100*c/n,'upper':100*(c+i)/n,'not_measured_accuracy':True}
    groups.append(row)
assert len(groups)==25 and sum(r['N'] for r in groups)==17035 and sum(r['I'] for r in groups)==31
assert sum(r['scored_n'] for r in code['groups'])==5804
combined=dict(computation_complete=True,complete=False,groups=groups,attempted_n=17035,valid_n=17004,invalid_n=31,
              incomplete_groups_n=8,benchmark_pooling=False,metric_revision=False,error_as_zero_added=False,
              decision='Planning directed frozen invalid with C/W/I and mathematical bounds; no retry or reclassification',
              code_cloud_root='oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/gate_f/subset_20261101T1400/code/')
(out/'combined_summary.json').write_text(json.dumps(combined,ensure_ascii=False,indent=2))
selected=json.loads((P/'invalid_select_attempt.json').read_text())
invalid=[json.loads(line) for line in selected['stdout'].splitlines() if line.startswith('{')]
assert len(invalid)==31
needed={(r['identity'],r['cell_key']) for r in invalid}
sealed={}
source=repo/'.planning/phase12/gate_c_cpu_repair_20261101T0258/formal/external_readback_20261101/raw_and_extractions.jsonl'
for line in source.open():
    r=json.loads(line)
    if (r['identity'],r['cell_key']) in needed:
        sealed[(r['identity'],r['cell_key'])]=r['extraction']
    if len(sealed)==31:break
targets={}
for benchmark in ('autologi','livecodebench'):
    for number,line in enumerate((assets/(benchmark+'_scoring.jsonl')).open(),1):
        r=json.loads(line)
        if any(k[0]==r['identity'] for k in needed):targets[r['identity']]=(r,number)
diagnostics=[]
for row in invalid:
    row=dict(row);identity=row['identity'];d=sealed[(identity,row['cell_key'])];target,number=targets[identity]
    row['target_source']=str(assets/('autologi_scoring.jsonl' if identity.startswith('autologi') else 'livecodebench_scoring.jsonl'))
    row['target_source_line']=number
    if row.get('error_type')=='NameError':
        row['classification']='source_verifier_missing_function'
        constraint=target['verifier']['Constraint_List_code'];inputs=target['verifier']['Inputs_Check_code']
        defs={n.name for n in ast.walk(ast.parse(inputs+'\n'+constraint)) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
        names=['constraint_1','constraint_5'] if identity.endswith('/685') else ['find_player']
        assert not set(names)&defs
        row['source_evidence']={'missing_definitions':names,'constraint_source':constraint,
                                'verified_by':'AST definitions in original Inputs_Check_code + Constraint_List_code; no execution'}
    elif identity.startswith('autologi'):
        row['classification']='candidate_triggered_native_verifier_exception'
        value=ast.literal_eval(d['value'])
        if row['error_type']=='TypeError':
            assert isinstance(value['Chinese_students'],list) and isinstance(value['Chinese_students'][0],dict)
            row['source_evidence']={'observed_candidate_shape':'Chinese_students=list[dict]; foreign_students=list[dict]',
                                    'native_operation':'inputs_check iterates student from list then tests membership in a set of names, causing unhashable dict',
                                    'source_excerpt':target['verifier']['Inputs_Check_code']}
        else:
            oatmeal=[day for day in value if ('oatmeal',2) in value[day]]
            sugar=[day for day in value if ('sugar',1) in value[day]]
            row['source_evidence']={'native_tuple_oatmeal2_matching_days':oatmeal,'native_tuple_sugar1_matching_days':sugar,
                                    'native_operation':'constraint_3 indexes oatmeal match[0]; constraint_6 indexes sugar match[0] when reached',
                                    'source_excerpt':target['verifier']['Constraint_List_code']}
    else:
        row['classification']='author_runner_exception_unresolved'
        code_ast=ast.parse(d['code'])
        row['source_evidence']={'mode':'functional','func_name':target['metadata']['func_name'],
                                'candidate_top_level_types':[type(n).__name__ for n in code_ast.body],
                                'adapter_source':'src/tflt/loopscope/phase12_followup_scoring_lcb_runner.py:120-130',
                                'author_source':str(assets/'livecodebench_assets/lcb_runner/evaluation/compute_code_generation_metrics.py')+':29-53',
                                'known_author_path':'check_correctness returns metadata_list[0] without an empty-list guard',
                                'limitation':'Only IndexError captured; no internal traceback. Empty metadata path is plausible, not established. No-print/ClassDef is normal functional code and not evidence of stdin failure.'}
    diagnostics.append(row)
counts=dict(Counter(row['classification'] for row in diagnostics))
assert counts=={'source_verifier_missing_function':20,'candidate_triggered_native_verifier_exception':8,'author_runner_exception_unresolved':3}
result={'count':31,'classes':counts,'rows':diagnostics,'no_candidate_or_private_execution_on_host':True,
        'no_reclassification':True,'no_retry':True,'cloud_projection_query':selected['query'],
        'no_full_cloud_scored_download':True}
for path in (P/'invalid_diagnostics.json',out/'invalid_diagnostics.json'):
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2))
lines=['# 31条未决评分记录证据','','所有记录沿冻结主规则保持correct=null；本表不新增实测accuracy。', '',
       '| identity | cell | 错误 | 分类 |','|---|---|---|---|']
for row in diagnostics:
    error=row.get('error_type',row.get('exception_type'))
    lines.append(f"| {row['identity']} | {row['cell_key']} | {error}: {row.get('error',row['score_status'])} | {row['classification']} |")
lines+=['','来源：原云scored.jsonl经OSS Select仅投影31条错误元数据；原A本地scoring源码；既有C本地封存决定。没有下载完整云评分明细，没有执行未知代码/private pickle，没有重新提取。',
        '', 'Auto缺失函数20条由原始verifier源码与AST定义集合直接支持。Auto候选触发8条由实际error和封存literal类型/成员匹配支持。',
        '', 'LCB三条均为functional题。捕获到作者check_correctness IndexError；源码存在metadata_list[0]未防空路径，但无内部堆栈，具体根因未确证。不能把三条无print的ClassDef代码当作stdin接口失败。',
        '', '每条源文件和行号、相关原生源码片段、诊断限制见invalid_diagnostics.json。']
(out/'INVALID_EVIDENCE.md').write_text('\n'.join(lines)+'\n')
subprocess.run(['/usr/bin/python3',str(P/'report.py')],check=True)
print(json.dumps({'groups':25,'attempted':17035,'valid':17004,'invalid':31,'classes':counts,'output':str(out)},ensure_ascii=False))
