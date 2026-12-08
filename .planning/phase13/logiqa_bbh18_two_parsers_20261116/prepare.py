import json,re,datetime,hashlib,collections
from pathlib import Path
B=Path(__file__).resolve().parent;P=B.parent/'logiqa_bbh18_20261110';ROOT=B.parents[3];V=P/'verification'
read=lambda p:[json.loads(l) for l in p.open()]
old=read(ROOT/'资产/报告/phase13/logiqa_bbh18_20261110/predictions_sealed.jsonl')
private={x['id']:x for x in json.loads((V/'private.json').read_text())};mapping={(x['group_id'],x['raw_path']) for x in json.loads((V/'raw_mapping.json').read_text())}
blind={x['id']:x for x in read(V/'blind_review.jsonl')};unique={x['id']:x for x in json.loads((V/'review_unique.json').read_text())};aliases=json.loads((V/'review_aliases.json').read_text());auto={x['id']:x for x in json.loads((V/'automatic.json').read_text())};choices={}
for p in V.glob('review_choices*.json'):choices.update(json.loads(p.read_text()))
panel={x['source_index']:x for x in read(P/'formal1_20261110150825/package/panel.jsonl')}
assert len(old)==9216 and len({(x['group_id'],x['identity']) for x in old})==9216
out=[];origins=collections.Counter();ends=collections.Counter()
for x in old:
 r=json.loads(Path(x['raw_path']).read_text());assert (x['group_id'],x['raw_path']) in mapping
 assert all(x[k]==r[k] for k in ['group_id','identity','source_index','task','truncated']);assert r['max_new_tokens']==8192 and r['target_gold_loaded'] is False
 t=r['raw_completion'];spec=r['answer_spec'];literal=r['task']=='boolean_expressions'
 opts=spec.get('options',[])
 if r['task']=='logiqa2':opts=[dict(label=a,text=b) for a,b in zip('ABCD',panel[r['source_index']]['options'])]
 legal=['True','False'] if literal else spec.get('labels') or [v['label'] for v in opts]
 assert legal and (x['prediction'] is None or x['prediction'] in legal)
 assert x['evidence'] in t
 if x['method']=='anonymous_semantic_review':
  z=blind[x['id']];u=unique[aliases[x['id']]]
  assert z['text']==u['text']==t and z['options']==u['options']==opts and z['truncated']==r['truncated']
  assert x['prediction']==choices[u['id']]
 else:assert x['prediction']==auto[x['id']]['prediction'] and not r['truncated']
 line=t.rstrip().split('\n')[-1];m=re.fullmatch(r'Final answer: \(([A-Z])\)',line);strict=m[1] if m and m[1] in legal else None
 independent=line[15] if len(line)==17 and line.startswith('Final answer: (') and line.endswith(')') and line[15] in legal else None
 assert strict==independent
 origin='repair5_5086906' if '/repair5_' in x['raw_path'] else 'repair2' if '/repair2_' in x['raw_path'] else 'formal1';origins[origin]+=1
 if literal:ends[line]+=1
 out.append(dict(id=x['id'],group_id=x['group_id'],identity=x['identity'],task=x['task'],source_index=x['source_index'],origin=origin,raw_path=x['raw_path'],truncated=x['truncated'],semantic=x['prediction'],semantic_method=x['method'],semantic_evidence=x['evidence'],exact=strict,exact_applicable=not literal,last_line=line,legal_labels=legal))
assert dict(origins)=={'repair2':3072,'repair5_5086906':2836,'formal1':3308}
with (B/'predictions_sealed.jsonl').open('x') as f:
 for x in out:f.write(json.dumps(x,ensure_ascii=False)+'\n')
seal=dict(sealed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),gold_read=False,rows=len(out),origins=dict(origins),semantic_reused_from=str(ROOT/'资产/报告/phase13/logiqa_bbh18_20261110/predictions_sealed.jsonl'),semantic_review_text_options_evidence_verified=True,exact_independent_literal_check=True,sha256=hashlib.sha256((B/'predictions_sealed.jsonl').read_bytes()).hexdigest())
(B/'seal.json').write_text(json.dumps(seal,indent=2))
print(json.dumps(seal,ensure_ascii=False));print('literal terminal forms',ends.most_common(10))
