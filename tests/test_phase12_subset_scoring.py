import copy
import unittest
from test_phase12_followup_population import full_artificial_inputs
from tflt.loopscope.phase12_followup_population import build_plan, schedule_for_plan
from tflt.loopscope.phase12_subset_scoring import admit, summarize, SCHEMA


class SubsetScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = full_artificial_inputs()
        plan = build_plan(cls.inputs)
        cls.expected = schedule_for_plan(cls.inputs, plan)
        cls.manifest = dict(schema=SCHEMA, scope='FORMAL_TEST', target_gold_loaded=False,
                            acquisition_complete=True, all_planned_identities_recorded=True,
                            both_supergpqa_decisions_sealed=True, expected_n=17035,
                            engineering_missing_n=0, planned_records=cls.expected, population_plan=plan)

    def test_aime8_complete_schedule_and_missing_or_fake64_rejected(self):
        self.assertEqual(len(admit(self.inputs, self.manifest)), 3197)
        broken = copy.deepcopy(self.manifest)
        broken['planned_records'].pop()
        with self.assertRaises(ValueError):
            admit(self.inputs, broken)
        broken = copy.deepcopy(self.manifest)
        broken['population_plan']['rollouts_per_question']['aime2025'] = 64
        with self.assertRaises(ValueError):
            admit(self.inputs, broken)

    def test_format_failure_stays_in_denominator_and_environment_invalid(self):
        scored = []
        for row in self.expected:
            if row['benchmark'] == 'aime2025':
                correct = row['rollout_index'] == 0
                scored.append(dict(row, extraction={'extraction_status':'ok' if correct else 'invalid_integer'},
                                   score={'correct':correct,'score_status':'COMPARED' if correct else 'EXTRACTION_FAILURE'}))
        result = summarize(scored, self.expected, ('aime2025',))
        self.assertTrue(result['complete'])
        for group in result['groups']:
            self.assertEqual((group['correct_n'], group['planned_n'], group['accuracy_percent']), (30,240,12.5))
            self.assertFalse(group['pass_at_k_or_vote'])
        scored[0]['score'] = {'correct':None,'score_status':'environment_unavailable'}
        result = summarize(scored, self.expected, ('aime2025',))
        self.assertFalse(result['complete'])
        self.assertIsNone(result['groups'][0]['accuracy_percent'])


if __name__ == '__main__':
    unittest.main()
