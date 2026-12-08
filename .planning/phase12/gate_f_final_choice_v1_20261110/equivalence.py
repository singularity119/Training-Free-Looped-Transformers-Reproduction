"""Identify AutoLogi representation-only differences before reading new scores."""
import ast
from collections import Counter

from prepare import RUN, SOURCE, key, read_rows, write_json
from score import old_value


def typed(value):
    # Keep ordered containers ordered and retain type distinctions. The only
    # ordering discarded here is a Python set's display order.
    kind=type(value).__name__
    if isinstance(value,dict):
        return kind,tuple((typed(k),typed(v)) for k,v in value.items())
    if isinstance(value,(list,tuple)):
        return kind,tuple(typed(v) for v in value)
    if isinstance(value,set):
        return kind,frozenset(typed(v) for v in value)
    return kind,repr(value)


def main():
    predictions={key(r):r for r in read_rows(RUN/'code_predictions.jsonl') if r['benchmark']=='autologi'}
    assert len(predictions)==5000
    equivalent=[]
    counts=Counter()
    for source in read_rows(SOURCE/'raw_and_extractions.jsonl'):
        row=predictions.get(key(source))
        if row is None:
            continue
        before=old_value('autologi',source['extraction'])
        variants=[]
        for field in ('automatic','prediction'):
            after=row[field]
            if before is not None and after is not None and before!=after:
                if typed(ast.literal_eval(before))==typed(ast.literal_eval(after)):
                    variants.append('final' if field=='prediction' else 'automatic')
                else:
                    counts[f'{field}_substantively_different']+=1
        if variants:
            counts.update(variants)
            equivalent.append({'identity':row['identity'],'cell_key':row['cell_key'],
                               'rollout_id':row['rollout_id'],'views':variants})
    write_json(RUN/'literal_equivalence.json',{'criterion':'ordered dict/list/tuple and typed atoms; unordered set members',
               'uses_new_scores':False,'counts':dict(counts),'rows':equivalent})
    print(dict(counts))


if __name__=='__main__':
    main()
