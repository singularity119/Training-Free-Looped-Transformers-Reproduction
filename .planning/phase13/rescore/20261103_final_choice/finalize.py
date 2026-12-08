import importlib.util,json,re
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('base',HERE.parent/'20261103_existing/rescore.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
b.OUT=b.ASSET/'报告/phase13/rescore_20261103_final_choice'
b.HERE=HERE
original_predictions=b.predictions

def predictions():
 rows,panel=original_predictions();review=[]
 for r in rows:
  if r['prediction'] is not None:continue
  raw=json.loads(Path(r['raw_record']).read_text());lines=raw['raw_completion'].splitlines()
  tail=[(i+1,l) for i,l in enumerate(lines) if l.strip()][-1]
  value=None
  if not r['truncated'] and r['unresolved_reason']=='unresolved':
   clean=re.sub(r'[*_`]', '', tail[1]).strip()
   m=re.fullmatch(r'(?:So )?(?:Final Answer|Answer):\s*\(?([A-F])\)?\.?',clean,re.I)
   if not m:m=re.fullmatch(r'\\boxed\{\(?([A-F])\)?\}',clean)
   assert m,(r,tail)
   value=m.group(1).upper()
  review.append({'identity':r['identity'],'arm':r['arm'],'prediction':value,'raw_record':r['raw_record'],
    'reason':'末尾明确选择覆盖早前试探；末行后无撤回' if value else '未完成终答或截断后仍推理/冲突，不从中途候选推断',
    'evidence':[{'line_number':i+1,'text':l} for i,l in list(enumerate(lines))[-28:]]})
  if value:r.update(prediction=value,source='manual_final_choice_review',unresolved_reason=None)
 assert len(review)==66 and sum(r['prediction'] is not None for r in review)==10
 (HERE/'review_66.json').write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n')
 return rows,panel
b.predictions=predictions
src=(HERE.parent/'20261103_existing/rescore.py').read_text()
main=src[src.index('def main():'):src.index("if __name__=='__main__':")]
main=main.replace("r['source']=='manual_15_date_final'", "r['source'].startswith('manual_')")
exec(main,b.__dict__)
b.main()
