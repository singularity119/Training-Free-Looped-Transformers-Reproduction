"""Synthetic-only lifecycle test; never opens project gold files."""
import importlib.util
import json
import random
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('postprocess', HERE / 'postprocess.py')
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)

def run():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp); results = root / 'results'; results.mkdir()
        rows = []
        for bench, task, identity in [('mmlu_pro', 'synthetic_mmlu', 'synthetic-m'),
            ('gpqa_main', 'synthetic_gpqa', 'synthetic-g:0'), ('logiqa2', 'synthetic_logiqa', 'synthetic-l'),
            ('bbh', 'boolean_expressions', 'synthetic-b')]:
            rows.append(dict(identity=identity, benchmark=bench, task=task, options=['one','two','three','four'], choice_labels=list('ABCD')))
        p.write_rows(root/'formal.jsonl', rows)
        m = json.loads((HERE/'freeze_v1/manifest.json').read_text())
        m['windows'][0]['population'] = 4; m['windows'][0]['total_pairs'] = 72
        m['counts'] = {b:1 for b in ['mmlu_pro','gpqa_main','logiqa2','bbh']}
        p.dump(root/'manifest.json', m)
        pending=[]; reviews=[]; decisions={}
        for c in m['windows'][0]['configurations']:
            for row in rows:
                rid=f'E{len(pending):06d}'; review=row['benchmark']=='logiqa2'
                pending.append(dict(identity=row['identity'],config_name=c['name'],benchmark=row['benchmark'],task=row['task'],
                    truncated=review,review_id=rid,prediction=None if review else ('True' if row['benchmark']=='bbh' else 'A'),needs_review=review))
                if review:
                    reviews.append(dict(review_id=rid,text='I choose A.',answer_domain=list('ABCD'),truncated=True))
                    decisions[rid]=dict(prediction='A',reason='synthetic complete choice',evidence='chars[0:11]: I choose A.')
        p.write_rows(results/'predictions_pending.jsonl',pending);p.write_rows(results/'anonymous_review.jsonl',reviews)
        p.dump(root/'decisions.json',decisions);p.dump(results/'coverage.json',{'synthetic':True,'unique_pairs':72})
        args=SimpleNamespace(manifest=root/'manifest.json',results=results,decisions=[root/'decisions.json'])
        # Incomplete seal blocks gold access, before any gold file even exists.
        args.gold_sources=root/'not_created.json'
        try:p.score(args)
        except FileNotFoundError:pass
        else:raise AssertionError('unsealed scoring accepted')
        assert not (results/'gold_access_started.json').exists()
        p.seal(args)
        order=list(range(4));random.Random(20261008).shuffle(order)
        golds={'mmlu_pro':[dict(identity='synthetic-m',answer_index=0)],
               'gpqa_main':[dict(identity='synthetic-g:0',option_source_indices=order,gold_letter='ABCD'[order.index(0)])],
               'logiqa2':[dict(identity='synthetic-l',target='(A)')],
               'bbh':[dict(identity='synthetic-b',target='true')]}
        paths={}
        for bench,gold in golds.items():
            path=root/(bench+'.jsonl');p.write_rows(path,gold);paths[bench]=str(path)
        p.dump(root/'gold_sources.json',paths);args.gold_sources=root/'gold_sources.json';p.score(args)
        p.dump(root/'receipt.json',{'synthetic':True,'job_id':'SYNTHETIC-NOT-A-JOB'})
        p.dump(root/'runtime.json',{'synthetic':True,'status':'SYNTHETIC_ONLY'})
        args.receipt=root/'receipt.json';args.runtime_evidence=[root/'runtime.json'];args.output=root/'report'
        p.report(args)
        text=(args.output/'REPORT.md').read_text();assert 'SYNTHETIC-NOT-A-JOB' in text
        assert 'Qwen' not in text and '4504902' not in text and 'ABSTAIN' not in text
        assert len(p.read(results/'predictions_sealed.jsonl'))==72
        print('PASS synthetic seal -> gold join -> score -> verified report; pre-seal gold access blocked; no actual gold opened')

if __name__=='__main__':run()
