import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from tflt.loopscope.phase12_pipeline import BENCHMARKS, CELLS, COUNTS, selected_cells

spec = importlib.util.spec_from_file_location('phase12_resume', Path(__file__).parents[1] / 'scripts/loopscope/phase12_resume.py')
resume = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resume)


class ResumeTests(unittest.TestCase):
    def test_prior_success_including_parse_failure_excluded_from_exact_full_missing_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);inputs=root/'inputs';inputs.mkdir();rows=[]
            for b in BENCHMARKS:
                batch=[dict(identity=f'{b}/{i}',benchmark=b,task=f'task-{i%27}' if b=='bbh' else b,user_message='synthetic test') for i in range(COUNTS[b])]
                (inputs/(b+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in batch));rows.extend(batch)
            cells=selected_cells();success=set()
            for rank in range(16):
                i,c=rank//5,CELLS[rank%5];success.add((i,c))
                record=dict(status='OK',canonical_index=i,cell_key=c,identity=rows[i]['identity'],cell=cells[c],seed=20261026+i,
                            raw_completion='no explicit final',extraction={'extraction_status':'no_answer'},generated_token_ids=[151645],
                            generated_token_count=1,target_gold_loaded=False,benchmark=rows[i]['benchmark'])
                path=root/'prior/runs'/('worker-%02d'%rank)/'records.jsonl';path.parent.mkdir(parents=True);path.write_text(json.dumps(record)+'\n')
            missing=[dict(canonical_index=i,cell_key=c) for i in range(len(rows)) for c in CELLS if (i,c) not in success]
            declared=root/'missing.json';declared.write_text(json.dumps(missing))
            result=resume.prepare(inputs,root/'prior',declared,root/'plan',16)
            self.assertEqual((result['successful'],result['missing']),(16,42899))
            self.assertTrue(result['disjoint_complete'])
            self.assertEqual(json.loads((root/'plan/missing.json').read_text()),missing)
            declared.write_text(json.dumps(missing[:-1]))
            with self.assertRaisesRegex(ValueError,'differs'):
                resume.prepare(inputs,root/'prior',declared,root/'invalid-plan',16)

    def test_cross_attempt_record_requires_frozen_recipe_and_complete_tokens(self):
        rows=[dict(identity='sample')];cells=selected_cells()
        record=dict(status='OK',canonical_index=0,cell_key='native',identity='sample',cell=cells['native'],seed=20261026,
                    raw_completion='',extraction={'extraction_status':'no_answer'},generated_token_ids=[151645],
                    generated_token_count=1,target_gold_loaded=False)
        self.assertEqual(resume.validate_record(record,rows,cells),(0,'native'))
        with self.assertRaises(ValueError):
            resume.validate_record(dict(record,seed=0),rows,cells)
        with self.assertRaises(ValueError):
            resume.validate_record(dict(record,generated_token_count=2),rows,cells)


if __name__=='__main__':unittest.main()
