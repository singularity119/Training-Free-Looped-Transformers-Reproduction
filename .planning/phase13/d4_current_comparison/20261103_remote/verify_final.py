import json,re,ast
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent;R=H.parents[3];A=R.parent/'资产';D=A/'数据/phase13/hpc_gpqa_history/20261103_d4_restored/phase11_d4_gpqa_main';O=A/'报告/phase13/d4_current_comparison_20261103_remote'
def read(p):return json.loads(p.read_text())
m=read(D/'manifest.json');pool={x['identity']:x for x in read(D/'inputs/phase11-gate-a-20261008T094044Z/gpqa_main-prepared/gpqa_main-pool.json')['rows']};commands=read(H/'historical_commands.json');n=0
for p,c in commands.items():
 assert Path(c['pool']).relative_to(m['remote_root'])==Path('inputs/phase11-gate-a-20261008T094044Z/gpqa_main-prepared/gpqa_main-pool.json')
 tele=[json.loads(s) for s in (Path(p)/'telemetry.jsonl').read_text().splitlines()]
 for x in tele:assert x['prefill_input_tokens']==len(pool[x['identity']]['input_ids']);n+=1
assert n==8064
rr=read(H/'rows.json');assert len(rr)==len({(x['identity'],x['arm']) for x in rr})==852
for x in rr:
 old=json.loads(Path(x['old_raw']).read_text().splitlines()[x['old_raw_line']-1]);new=read(Path(x['current_raw']));assert old['identity']==new['identity']==x['identity'];assert x['old_length']==len(old['generated_token_ids']);assert x['current_length']==len(new['generated_token_ids']);j=x['first_token_divergence_0based']
 if j is not None:
  a=old['generated_token_ids'];b=new['generated_token_ids'];assert a[:j]==b[:j];assert j==min(len(a),len(b)) or a[j]!=b[j]
 assert x['direction']==('gain' if not x['old_correct'] and x['current_correct'] else 'loss' if x['old_correct'] and not x['current_correct'] else 'both_correct' if x['old_correct'] else 'both_not_correct')
review=read(O/'翻转原文.json');assert len(review)==165;assert {(x['identity'],x['arm']) for x in review}=={(x['identity'],x['arm']) for x in rr if x['direction'] in ['gain','loss']}
page=(O/'逐题复核.html').read_text();script=page.split('<script>')[1].split('</script>')[0];(H/'page_check.js').write_text(script)
current=read(H/'current_commands.json');env=read(H/'environment_summary.json');env['current']['source_commit_from_command_args']=dict(Counter(x['source_commit'] for x in current.values()));(H/'environment_summary.json').write_text(json.dumps(env,ensure_ascii=False,indent=2)+'\n')
summary={'all_old_command_pool_bindings_checked':1423,'old_telemetry_input_length_checked':n,'same426_pair_raw_and_first_divergence_reread':852,'complete_gain_loss_cases_checked':165,'html_script_syntax':'pending_node_check','browser_visual_QA':'local_file_protocol_blocked_by_browser_security_policy; no workaround attempted'};(H/'final_verification.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');print(summary)
