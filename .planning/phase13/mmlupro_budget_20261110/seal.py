import json,hashlib,datetime
from pathlib import Path
b=Path(__file__).parent
read=lambda n:[json.loads(l) for l in (b/n).open()]
r=read('reviews.jsonl');u=read('unique_blind.jsonl');m=read('mapping.private.jsonl');unchanged=read('unchanged.jsonl')
assert len(r)==len(u)==627 and len({x['review_id'] for x in r})==627
by={x['review_id']:x for x in r+unchanged};assert len(by)==7218
out=[]
for x in m:
 y=by[x['review_id']];out.append({**x,'prediction':y['prediction'],'reason':y['reason']})
p=b/'sealed_predictions.jsonl'
with p.open('x') as f:
 for x in out:f.write(json.dumps(x,ensure_ascii=False)+'\n')
s=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),N=len(out),gold_joined=False,review_scope='All 627 cutoff terminal contexts screened, selected expanded contexts and earlier commitment signal screening; 6591 exact unchanged completions inherit prior sealed v1 labels',limitation='Reviewer previously knew full-output aggregate scores; this is post-hoc cutoff analysis, not a fresh independent blinded experiment.')
(b/'prediction_seal.json').write_text(json.dumps(s,indent=2)+'\n');print(s)
