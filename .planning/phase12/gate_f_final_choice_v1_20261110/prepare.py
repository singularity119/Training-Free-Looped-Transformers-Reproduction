"""Produce the full automatic view and pseudonymous gold-free review rows."""
from collections import Counter
from pathlib import Path
import json
import random
import sys

from extract import predict


RUN = Path(__file__).resolve().parent
SOURCE = RUN.parent/'gate_c_cpu_repair_20261101T0258/formal/external_readback_20261101'
BENCHMARK_N = {'autologi':1000,'aime2025':240,'zebralogic':1000,'livecodebench':167,'supergpqa':1000}


def read_rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def key(row):
    return row['identity'],row['cell_key'],row['rollout_id']


def put(stream, row):
    stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')


def write_json(path, row):
    with path.open('x') as stream:
        json.dump(row,stream,ensure_ascii=False,allow_nan=False,indent=2)
        stream.write('\n')


def prepare(output):
    output.mkdir(exist_ok=False)
    manifest = json.loads((SOURCE/'sealed_blind_seal.json').read_text())
    expected = {key(row):row for row in manifest['planned_records']}
    assert len(expected) == 17035 and manifest['target_gold_loaded'] is False
    assert Counter((r['benchmark'],r['cell_key']) for r in expected.values()) == {
        (bench,cell):n for bench,n in BENCHMARK_N.items() for cell in manifest['population_plan']['cell_keys']}
    wanted = {k[0] for k in expected}
    public = {}
    for benchmark in BENCHMARK_N:
        for row in read_rows(SOURCE/'inference'/f'{benchmark}.jsonl'):
            if row['identity'] in wanted:
                assert not {'gold','answer','answer_letter','canonical_answer','target','score','verifier'}.intersection(row)
                public[row['identity']] = (row['answer_spec'],row.get('options',[]))
    assert set(public) == wanted
    order = list(range(1,17036))
    random.Random(20261110).shuffle(order)
    seen = set()
    counts = Counter()
    review_rows = []
    with (output/'automatic.jsonl').open('x') as decisions:
        for line, record in enumerate(read_rows(SOURCE/'raw_and_extractions.jsonl'),1):
            k = key(record)
            assert k in expected and k not in seen
            seen.add(k)
            benchmark = record['benchmark']
            assert benchmark == expected[k]['benchmark']
            raw = record['raw_record']
            assert raw['status']=='OK' and raw['target_gold_loaded'] is False
            text = raw['raw_completion']
            spec,options = public[k[0]]
            decision = predict(text,benchmark,spec,options,raw['truncated'])
            opaque = f'R{order[line-1]:05d}'
            counts[(benchmark,decision['prediction'] is not None,decision['reason'])] += 1
            put(decisions,{'review_id':opaque,'identity':k[0],'cell_key':k[1],'rollout_id':k[2],
                           'benchmark':benchmark,'source_line':line,'truncated':raw['truncated'],**decision})
            if decision['prediction'] is None or len(decision['events'])>1 or raw['truncated']:
                start = max(0,len(text)-1800)
                review_rows.append({'review_id':opaque,'benchmark':benchmark,'options':options,
                                    'answer_spec':spec,'truncated':raw['truncated'],
                                    'automatic_prediction':decision['prediction'] is not None,
                                    'automatic_reason':decision['reason'],'tail_start':start,
                                    'tail':text[start:],'events':decision['events'][-10:]})
    assert seen == set(expected)
    with (output/'review_view.jsonl').open('x') as stream:
        for row in sorted(review_rows,key=lambda r:r['review_id']):
            put(stream,row)
    write_json(output/'coverage.json',{'records':len(seen),'review_queue':len(review_rows),
        'gold_and_old_scores_opened':False,'counts':[dict(benchmark=b,accepted=a,reason=r,n=n)
            for (b,a,r),n in sorted(counts.items())]})
    print(json.dumps({'records':len(seen),'review_queue':len(review_rows),
                      'accepted':sum(n for (_,ok,_),n in counts.items() if ok)}))


if __name__=='__main__':
    prepare(Path(sys.argv[1]))
