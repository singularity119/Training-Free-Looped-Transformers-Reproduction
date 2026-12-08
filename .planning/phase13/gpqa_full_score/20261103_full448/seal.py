# -*- coding: utf-8 -*-
import json,datetime
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[3]
def read(p):return json.loads(p.read_text())
def save(n,x):
 p=H/n;assert not p.exists();p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
blind={x['review_id']:x for x in read(H/'blind_review.json')};decisions=[(11,None,'末尾仍在B/C之间比较且句子中断，没有完成单义承诺。','Between B and C, which has the aliphatic signals'),(27,'B','最后完整Final answer B后是解释题目可能有误的附注，没有撤回B。','Final answer: B  \n (Note: There may be an error'),(30,'B','末尾反复确认B，is not在讨论指令格式而不是撤回答案；最后完成选择仍B。','Final answer: B  \n (B)  \n is not.'),(33,None,'虽多次写C，但最后再次检查不同中微子数量的假设，停在条件计算，未完成新的最终承诺；不把中途C当最终选择。','So if the number of neutrinos is 10^15, then it would be 35.'),(36,'C','前面A已被随后明确C覆盖；末尾连续完整C.35，最后C.3为同一答案文本截断，没有新选择或撤回。','I think I have to stop.'),(46,None,'末尾仍在讨论候选C与反应过程且句子未完成，没有最终承诺。','But not from our sequence.\n\nPerhaps the ring'),(47,'A','后段明确改选A，重复确认；最后仅讨论box排版，不自信不构成撤回。','Final answer: A  \nBut let\'s box it.')]
reviews=[]
for i,p,reason,e in decisions:
 t=blind[i]['text'];assert e in t;pos=t.rfind(e);reviews.append({'review_id':i,'prediction':p,'reason':reason,'evidence':e,'evidence_line':t[:pos].count('\n')+1,'view':'options/full text/candidates/truncation; no arm/identity/gold'})
new=read(H/'new_script_predictions.json');by={x['review_id']:x for x in reviews}
for x in new:
 if x['prediction'] is None:
  v=by[x['review_id']];x.update(prediction=v['prediction'],source='manual_difficult_case_v1',manual_reason=v['reason'],manual_evidence=v['evidence'],manual_evidence_line=v['evidence_line'])
old=read(R/'.planning/phase13/gpqa_partial_parse/20261103_snapshot/predictions_sealed.json');allrows=old+new;assert len(allrows)==len({(x['identity'],x['cell_key']) for x in allrows})==2688
save('manual_reviews.json',reviews);save('new_predictions_sealed.json',new);save('predictions_sealed.json',allrows);save('parse_seal.json',{'time':datetime.datetime.now().astimezone().isoformat(),'inherited_unchanged':2633,'new':55,'new_automatic':48,'new_manual_reviewed':7,'new_manual_recovered':4,'new_U':3,'gold_accessed_for_new_parsing':False,'historical_gold_previously_seen':True,'rule':'明确最终选择v1','old_prediction_corrections':0})
print('SEALED',len(allrows),'new parsed',sum(x['prediction'] is not None for x in new))
