"""Apply recorded blind semantic decisions and close the full prediction panel."""
import json
import re

from extract import balanced_end, grid_value, predict
from prepare import RUN, SOURCE, key, put, read_rows, write_json


def main():
    automatic=list(read_rows(RUN/'final_automatic/automatic.jsonl'))
    assert len(automatic)==17035 and len({key(row) for row in automatic})==17035
    review=json.loads((RUN/'review.json').read_text())
    decisions=review['rows']
    assert len(decisions)==27
    review_view={r['review_id']:r for r in read_rows(RUN/'final_automatic/review_view.jsonl') if r['review_id'] in decisions}
    selected_lines={r['source_line']:r for r in automatic if r['review_id'] in decisions}
    assert len(selected_lines)==27
    amendments={}
    with (RUN/'semantic_review_evidence.jsonl').open('x') as evidence:
        for number,source in enumerate(read_rows(SOURCE/'raw_and_extractions.jsonl'),1):
            row=selected_lines.get(number)
            if row is None:
                continue
            assert key(row)==key(source)
            opaque=row['review_id']
            mode,reason,*span=decisions[opaque]
            text=source['raw_record']['raw_completion']
            start,end=row['support_start'],row['support_end']
            value=row['prediction']
            if mode=='unresolved':
                start=max(0,start-170)
                value=None
            elif mode=='final_solution_field':
                matches=list(re.finditer(r'(?m)^[ \t]*"final_solution"\s*:\s*(\{)',text))
                assert len(matches)==1
                start=matches[0].start(1)
                end=balanced_end(text,start)
                assert end is not None
                value=grid_value(text[start:end])
                assert value is not None
            elif mode=='event':
                start,end=span
                assert any(e['start']==start and e['end']==end and not e['issue'] for e in row['events'])
                public=review_view[opaque]
                value=predict(text[start:end],row['benchmark'],public['answer_spec'],public['options'],False)['prediction']
                assert value is not None
            else:
                assert mode=='retain'
            result={'review_id':opaque,'benchmark':row['benchmark'],'prediction':value,'review_action':mode,
                    'reason':reason,'support_start':start,'support_end':end,
                    'support_line_start':text.count('\n',0,start)+1,'support_line_end':text.count('\n',0,end)+1,
                    'support_text':text[start:end],'changed':value!=row['prediction']}
            if result['changed']:
                amendments[opaque]=result
            put(evidence,result)
    assert len(amendments)==6
    with (RUN/'predictions_sealed.jsonl').open('x') as all_stream, (RUN/'code_predictions.jsonl').open('x') as code:
        for row in automatic:
            reviewed=amendments.get(row['review_id'])
            result={k:row[k] for k in ('review_id','identity','cell_key','rollout_id','benchmark','source_line','truncated')}
            result.update(automatic=row['prediction'],automatic_reason=row['reason'],
                          method='assistant_semantic_review' if reviewed else 'automatic_v1',
                          reviewed=row['review_id'] in decisions)
            result.update({k:(reviewed or row)[k] for k in ('prediction','reason','support_start','support_end','support_line_start','support_line_end')})
            put(all_stream,result)
            if row['benchmark'] in ('autologi','livecodebench'):
                put(code,result)
    write_json(RUN/'prediction_seal.json',{'records':17035,'code_records':5835,'reviewed':27,'changed_by_review':len(amendments),
        'source':str(SOURCE/'raw_and_extractions.jsonl'),'source_schedule':str(SOURCE/'sealed_blind_seal.json'),
        'prediction_file':'predictions_sealed.jsonl','scoring_targets_joined':False,
        'prior_aggregate_outcomes_seen':True,'analysis_type':'posthoc_rescore','automatic_coverage':17035})
    print('17035 predictions sealed. No targets or old scores joined.')


if __name__=='__main__':
    main()
