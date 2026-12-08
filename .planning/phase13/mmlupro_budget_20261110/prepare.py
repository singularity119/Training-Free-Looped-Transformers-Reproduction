import json,sys,random
from pathlib import Path
sys.path[:0]=['src','scripts/loopscope']
from phase13_mmlupro_extract import auto
b=Path(__file__).parent;old=Path('.planning/phase13/mmlupro10_20261110/scoring_20261110')
tp=Path('../资产/数据/phase12/gate_b_20261026T1040Z/tokenizer/tokenizer.json');tok=json.loads(tp.read_text());v={i:s for s,i in tok['model']['vocab'].items()};v.update({x['id']:x['content'] for x in tok['added_tokens']});special={x['id'] for x in tok['added_tokens'] if x.get('special')}
bs=list(range(33,127))+list(range(161,173))+list(range(174,256));cs=bs[:];n=0
for x in range(256):
 if x not in bs:bs.append(x);cs.append(256+n);n+=1
rev={chr(c):a for a,c in zip(bs,cs)}
def decode(ids):
 chunks=[];buf=bytearray()
 for i in ids:
  if i in special:
   chunks.append(buf.decode('utf-8',errors='replace'));buf.clear();chunks.append(v[i])
  else:buf.extend(rev[c] for c in v[i])
 chunks.append(buf.decode('utf-8',errors='replace'));return ''.join(chunks)
rows=[json.loads(l) for l in (old/'sealed_predictions.jsonl').open()];rows=[x for x in rows if x['group_id'] in ['Native','LoopK2','K2_current_t_lambda0.9']];random.Random(20261110).shuffle(rows)
private=[];blind=[];reuse=[];count=0
for r in rows:
 raw=json.loads(Path(r['raw_path']).read_text());ids=raw['generated_token_ids'];assert len(ids)==raw['generated_token_count'];assert decode(ids)==raw['generated_text_with_special_tokens'],r['review_id'];count+=1
 for cap in [2048,4096]:
  rid=f'T{len(private):05}';private.append(dict(review_id=rid,identity=r['identity'],group_id=r['group_id'],cap=cap,raw_path=r['raw_path'],original_review_id=r['review_id'],original_length=len(ids),actually_cut=len(ids)>cap))
  if len(ids)<=cap:reuse.append(dict(review_id=rid,prediction=r['prediction'],reason='Exact unchanged completion; inherits sealed v1 prediction'))
  else:
   text=decode(ids[:cap]);assert text==raw['generated_text_with_special_tokens'][:len(text)] or text.endswith('\ufffd')
   blind.append(dict(review_id=rid,choices=raw['choices'],completion=text,truncated=True,auto_candidate=auto(text,raw['choices'],True)))
for name,rs in [('mapping.private.jsonl',private),('blind.jsonl',blind),('unchanged.jsonl',reuse)]:
 with (b/name).open('x') as f:
  for x in rs:f.write(json.dumps(x,ensure_ascii=False)+'\n')
(b/'preparation.json').write_text(json.dumps(dict(source_records=count,predictions=len(private),cut=len(blind),unchanged=len(reuse),decoder_source=str(tp),full_special_text_exact_match=count,gold_loaded=False,prior_full_output_scores_known=True),indent=2)+'\n');print((b/'preparation.json').read_text())
