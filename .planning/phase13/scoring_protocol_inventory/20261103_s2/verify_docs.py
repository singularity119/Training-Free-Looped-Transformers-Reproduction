from pathlib import Path
import re,json
from tflt.loopscope.phase11_accuracy import extract_final_answer
from tflt.loopscope.phase11_posthoc import extract_s1
from tflt.loopscope.phase11_s2 import extract_s2
H=Path(__file__).resolve().parent;R=H.parents[3];O=R.parent/'资产/报告/评分统计口径'
cases=[('Final answer: (B)',['B','B','B']),('final answer： b.',[None,'B','B']),('Final answer: (B)\nFinal answer: (B)',[None,None,'B']),('Final answer: A\nFinal answer: B',[None,None,None]),('**Final answer: B**',[None,None,None]),('Final answer: B. Blue',[None,None,None]),('The answer is B',[None,None,None]),('Final answer: B\nNo, I choose C instead.',[None,'B','B']),('214 is in the range 200-220',[None,None,None])]
results=[]
for text,expected in cases:
 actual=[extract_final_answer(text,list('ABCD'))['predicted_label'],extract_s1(text)['predicted_label'],extract_s2(text)['predicted_label']]
 assert actual==expected,(text,actual,expected)
 results.append({'synthetic_text':text,'S0_S1_S2':actual})
links=set();files=list(O.glob('*_v1.md'))+[R.parent/'资产/报告/phase13/明确最终选择与统计口径_v1.md']
for f in files:
 for target in re.findall(r'\]\((/[^)]+)\)',f.read_text()):
  p=Path(re.sub(r':\d+$','',target));assert p.exists(),(f,p);links.add(p)
evidence=[]
for p in sorted(links):
 if p.is_file() and p.suffix in ['.py','.md']:
  lines=p.read_text().splitlines();hits=[{'line':i+1,'text':l} for i,l in enumerate(lines) if re.search(r'S2|S1_PATTERN|BOOTSTRAP_SEED|FAMILY_COUNTS|Holm|invalid|accuracy=null|final区域',l)]
  evidence.append({'path':str(p),'selected_direct_lines':hits[:8]})
(H/'verification.json').write_text(json.dumps({'status':'PASS','synthetic_examples':results,'checked_documents':list(map(str,files)),'local_links':len(links),'historical_data_rescored':False},ensure_ascii=False,indent=2)+'\n')
(H/'source_index.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
print({'status':'PASS','examples':len(results),'documents':len(files),'links':len(links)})
