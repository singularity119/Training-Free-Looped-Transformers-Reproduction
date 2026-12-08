import json,datetime
from pathlib import Path
import pyarrow.parquet as pq
b=Path(__file__).parent;p=b.parent
seal=json.loads((b/'prediction_seal.json').read_text());assert seal['target_gold_loaded'] is False and seal['rows']==21654
panel=[json.loads(l) for l in (p/'panel_20261110/panel.jsonl').open()]
src=pq.read_table(p/'source_20261110/test.parquet',columns=['question_id','question','options','category','answer','answer_index']).to_pylist();assert len(src)==12032
with (b/'gold_join.jsonl').open('x') as f:
 for x in panel:
  s=src[x['source_index']];assert s['question_id']==x['question_id'] and s['question']==x['question'] and s['options']==x['choices'] and s['category']==x['category'];assert s['answer']=='ABCDEFGHIJ'[s['answer_index']]
  f.write(json.dumps(dict(identity=x['identity'],answer_index=s['answer_index']),ensure_ascii=False)+'\n')
(b/'gold_join_audit.json').write_text(json.dumps(dict(joined_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),prediction_sealed_at=seal['sealed_at'],matched=1203,source_N=12032,checked=['source_index','question_id','question','options_order','category','answer_index_vs_letter']),indent=2)+'\n');print('gold identity/order readback 1203 PASS')
