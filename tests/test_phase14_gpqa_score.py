import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tflt.loopscope.phase14_gpqa import GPQA_ID_PREFIX, PROMPT, write_json

SPEC = importlib.util.spec_from_file_location('phase14_gpqa_score',
    Path(__file__).resolve().parents[1]/'scripts/loopscope/phase14_gpqa_score.py')
SCORE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCORE)


class ScoreBarrierTests(unittest.TestCase):
    def test_gold_is_after_complete_three_group_seal(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            rows = []
            for i in range(448):
                row = {'identity': GPQA_ID_PREFIX+str(i), 'source_index': i,
                    'task': 'gpqa_main', 'question': 'synthetic', 'choices': list('abcd'),
                    'choice_labels': list('ABCD'), 'input_ids': [1], 'prompt': 'synthetic',
                    'displayed_choice_indices': list(range(4))}
                row['user_message'] = PROMPT.format(question='synthetic', **{
                    'choice_'+str(j): choice for j, choice in enumerate(row['choices'])})
                rows.append(row)
            roots = {}
            raw = base/'raw.json'
            write_json(raw, {'input_token_ids': [1], 'generated_tokens': 1,
                'truncated': False, 'elapsed_seconds': .1})
            for group in SCORE.GROUPS:
                root = base/group
                roots[group] = root
                write_json(root/'run_manifest.json', {'launch': {
                    'group': group, 'gpqa_pool': 'unused', 'attempt_id': 'one'},
                    'expected': 448, 'target_gold_loaded': False})
                (root/'inputs').mkdir()
                SCORE.write_jsonl(root/'inputs/panel.jsonl', rows)
                write_json(root/'global_coverage.json', {'status': 'RAW_COMPLETE_448',
                    'group': group, 'allocated_gpu_hours': 1, 'elapsed_seconds': 450})
            output = base/'score'
            def seal(root, group, prepared, attempts):
                return {'complete': True, 'valid': 448}, [
                    {'identity': r['identity'], 'source_index': i, 'record': str(raw),
                     'answer': 'A' if i < 200 else ('B' if i < 400 else None)}
                    for i, r in enumerate(rows)]
            def gold(path, identities):
                self.assertTrue((output/'aggregate_barrier.json').exists())
                self.assertTrue(all((output/(g+'_extraction_sealed.json')).exists()
                                    for g in SCORE.GROUPS))
                return {identity: 'A' for identity in identities}
            with patch.object(SCORE, 'load_pool', return_value=rows), \
                 patch.object(SCORE, 'seal_group', side_effect=seal), \
                 patch.object(SCORE, 'verify_gold', side_effect=gold), \
                 contextlib.redirect_stdout(io.StringIO()):
                summary = SCORE.run(roots, base/'unopened_gold', output)
            for result in summary['groups'].values():
                self.assertEqual((result['C'], result['W'], result['U'], result['N']),
                                 (200, 200, 48, 448))
            with patch.object(SCORE, 'load_pool', return_value=rows), \
                 patch.object(SCORE, 'seal_group', return_value=({'complete': False, 'valid': 447}, [])), \
                 patch.object(SCORE, 'verify_gold') as gold_reader:
                with self.assertRaises(ValueError):
                    SCORE.run(roots, base/'unopened_gold', base/'incomplete')
                gold_reader.assert_not_called()


if __name__ == '__main__':
    unittest.main()
