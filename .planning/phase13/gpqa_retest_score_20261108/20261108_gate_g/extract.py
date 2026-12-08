import json, re, random
from pathlib import Path
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parent
RUN=ROOT.parents[1]/'gpqa_retest_20261104/full/20261104T094719Z_r3'
def read(p):
    with p.open() as f: return [json.loads(x) for x in f if x.strip()]
def write(p, rows):
    with p.open('x') as f:
        for x in rows: f.write(json.dumps(x,ensure_ascii=False)+'\n')
def norm(t): return re.sub(r'\s+',' ',t.replace('**','').replace('$','')).strip().rstrip('.').casefold()
def auto(t, choices, truncated):
    if truncated: return None
    m=re.search(r'(?im)^\s*(?:\*\*)?Final answer\s*:?\s*(?:\*\*)?\s*\(?([ABCD])\)?(?:\*\*)?\s*([\s\S]*?)\s*$',t)
    # Select terminal marker, not earlier reasoning sections.
    ms=list(re.finditer(r'(?im)^\s*(?:\*\*)?Final answer\s*:?\s*(?:\*\*)?\s*\(?([ABCD])\)?(?:\*\*)?\s*',t))
    if not ms: return None
    m=ms[-1]; tail=t[m.end():].strip()
    if tail and norm(tail) not in ['',norm(choices[ord(m[1])-65])]: return None
    # An immediately preceding final label with attached contradictory text needs review.
    prev=t[max(0,m.start()-1000):m.start()]
    for q in re.finditer(r'(?im)^\s*Final answer:\s*\(?([ABCD])\)?\s*([^\n]+)',prev):
        other=[i for i,c in enumerate(choices) if norm(q[2])==norm(c)]
        if other and other!=[ord(q[1])-65]: return None
    return dict(predicted_letter=m[1],support=t[m.start():],support_start=m.start(),support_end=len(t))
assert auto('Final answer: (B)', ['x','y','z','q'],False)['predicted_letter']=='B'
assert auto('Final answer: (B) x', ['x','y','z','q'],False) is None
assert auto('Final answer: (B)\nBut maybe A', ['x','y','z','q'],False) is None
assert auto('Final answer: (B)', ['x','y','z','q'],True) is None
if __name__=='__main__':
    index=read(RUN/'canonical_local_index.jsonl'); random.Random(20261108).shuffle(index)
    preds=[]; reviews=[]; mapping=[]
    for n,x in enumerate(index):
        d=json.loads(Path(x['local_path']).read_text()); t=d['raw_completion']; a=auto(t,d['choices'],d['truncated'])
        rid=f'R{n:05d}'
        p=dict(review_id=rid,identity=x['identity'],group=x['group_id'],source_index=x['source_index'],raw_path=x['local_path'],truncated=d['truncated'],rule_version='explicit_final_choice_v1',choices=d['choices'])
        if a: p.update(a,source='automatic',unresolved_reason=None)
        else:
            p.update(predicted_letter=None,source='pending_review')
            reviews.append(dict(review_id=rid,choices=d['choices'],completion=t,truncated=d['truncated']))
        preds.append(p)
    write(ROOT/'initial_predictions.jsonl',preds)
    for i in range(3): write(ROOT/f'blind_review_{i}.jsonl',reviews[i::3])
    print(json.dumps(dict(total=len(preds),automatic=len(preds)-len(reviews),review=len(reviews),created=datetime.now(timezone.utc).isoformat())))
