import json,re
from pathlib import Path
H=Path(__file__).resolve().parent;a=json.loads((H/'blind.json').read_text());out=[]
for r in a:
 lines=r['text'].splitlines();last=next((i,l.strip()) for i,l in reversed(list(enumerate(lines))) if l.strip())
 m=re.fullmatch(r'Final answer:\s*\(?([A-D])\)?[.]?\s*(.*?)\s*',last[1],re.I)
 if m:
  prediction=m[1].upper();reason='明确末行final选择；没有后续撤回';mode='terminal_script_with_option_text_check'
  if m[2]:assert m[2]==next(o['text'] for o in r['options'] if o['label']==prediction)
 elif r['id']==26:
  prediction='B';reason='末尾I will go with B已完成承诺；之后仅未完成Final单词，没有撤回';mode='manual_terminal_context'
 elif r['id']==114:
  assert last[1]=='214 is in the range 200-220'
  prediction=next(o['label'] for o in r['options'] if o['text']=='200-220')
  reason='末尾完整写出所求总和及唯一选项文本200-220；无需重新计算或解题即可映射；长度上限不抹去已完成答案。保留旧null作为保守敏感性。';mode='manual_full_output_exact_text_mapping'
 else:
  assert r['id'] in [35,54,128,167,178,237]
  prediction=None;reason='重复推理、试探后仍继续或数值未写完，没有完成最终承诺';mode='manual_terminal_context'
 out.append({'id':r['id'],'prediction':prediction,'reason':reason,'mode':mode,'priority':r['priority'],'truncated':r['truncated'],'last_line_number':last[0]+1,'last_line':last[1],'evidence_tail':r['text'][-1800:]})
(H/'predictions_before_join.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print({'reviewed':len(out),'parsed':sum(r['prediction'] is not None for r in out),'null':sum(r['prediction'] is None for r in out)})
