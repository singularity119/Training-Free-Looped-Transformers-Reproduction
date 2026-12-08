"""Combine completed gold-free reviews and automatic extraction, then seal."""
import argparse,json,datetime
from pathlib import Path
read=lambda p:[json.loads(l) for l in Path(p).open()]
def main():
 a=argparse.ArgumentParser();a.add_argument('--prepared',required=True);a.add_argument('--reviews',required=True);a.add_argument('--output',required=True);args=a.parse_args();b=Path(args.prepared)
 private=read(b/'private.jsonl');auto=read(b/'automatic.jsonl');blind={x['id']:x for x in read(b/'blind_review.jsonl')};reviews=read(args.reviews);assert len(reviews)==len({x['id'] for x in reviews}) and {x['id'] for x in reviews}==set(blind)
 for x in reviews:
  r=blind[x['id']];assert x['prediction'] is None or x['prediction'] in r['answer_domain'];assert x['evidence'] and x['evidence'] in r['text'];assert x['reason'];x['method']='semantic_blind_review'
 decisions={x['id']:x for x in auto+reviews};assert len(decisions)==len(private)==17304 and {x['id'] for x in private}==set(decisions)
 rows=[]
 for x in private:
  d=decisions[x['id']];assert d['prediction'] is None or d['prediction'] in x['legal_labels'];rows.append(x|{k:d[k] for k in ['prediction','method','evidence']}|({'reason':d['reason']} if 'reason' in d else {}))
 o=Path(args.output);o.mkdir(parents=True,exist_ok=False)
 with (o/'predictions.jsonl').open('x') as f:
  for x in rows:f.write(json.dumps(x,ensure_ascii=False)+'\n')
 (o/'seal.json').write_text(json.dumps(dict(rows=len(rows),gold_read=False,sealed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),review=len(reviews),source_prepared=str(b.resolve())),indent=2))
 print('Sealed',len(rows),'predictions without gold')
if __name__=='__main__':main()
