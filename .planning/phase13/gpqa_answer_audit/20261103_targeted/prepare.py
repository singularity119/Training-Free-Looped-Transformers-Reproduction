import json,random,re
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[3];A=R.parent/'资产'
a=json.loads((A/'报告/phase13/rescore_20261103_final_choice/per_item.json').read_text());rows=[r for r in a if r['stratum']=='gpqa_main' and r['arm'] in ['C2','LoopK2']];by={(r['identity'],r['arm']):r for r in rows}
scan={(r['identity'],r['cell_key']):r for r in json.loads((R/'.planning/phase13/format_diagnosis/20261103_followup/scan.json').read_text())}
random.Random(20261103).shuffle(rows);blind=[];mapping=[]
for i,r in enumerate(rows):
 raw=json.loads(Path(r['raw_record']).read_text());d=scan[r['identity'],r['arm']]
 priority=(by[r['identity'],'C2']['correct']!=by[r['identity'],'LoopK2']['correct'] or r['prediction'] is None or r['source']!='original_canonical' or r['truncated'] or len(d['candidate_values'])>1 or d['unknown_payload_count']>0)
 blind.append({'id':i,'priority':priority,'truncated':r['truncated'],'options':d['options'],'text':raw['raw_completion']})
 mapping.append({'id':i,**r})
(H/'blind.json').write_text(json.dumps(blind,ensure_ascii=False,indent=2)+'\n');(H/'private_join.json').write_text(json.dumps(mapping,ensure_ascii=False,indent=2)+'\n')
print({'total':len(rows),'priority':sum(x['priority'] for x in blind)})
# Only terminal lines, no old predictions/arm/gold in reviewer display.
for r in blind:
 lines=[(i+1,l) for i,l in enumerate(r['text'].splitlines()) if l.strip()]
 print(r['id'], 'P' if r['priority'] else '', 'TRUNC' if r['truncated'] else '',repr(lines[-1][1][-240:]))
