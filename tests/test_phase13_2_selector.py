import math
import unittest

from tflt.loopscope.phase13_2.selector import analyze, fit_turn
from tflt.loopscope.phase6_mmlu5_v3_selector import compute_rate_statistics, decide_terminal


def curves(rates):
    h, k = [100.0], [0.0]
    for r in rates:
        h.append(h[-1]-r)
        k.append(k[-1]+r)
    return [h,k]


class SelectorTests(unittest.TestCase):
    def test_boundary_and_constant_abstain(self):
        p = curves([1.0]*32)
        out = analyze(p, [p,p], formal=False)
        self.assertEqual(out['selector_decision'], 'ABSTAIN_NO_V3_ELIGIBLE')
        self.assertEqual([r['window_half_open'] for r in out['candidates']], [f'{s}:{s+4}' for s in range(10,19)])
        self.assertTrue(all(r['G_H']==1 for r in out['candidates']))

    def test_analytic_turn_and_steady_bootstrap(self):
        r = [1.0]*32
        r[12:] = [3.0]*20
        t = fit_turn(r,10)
        self.assertEqual(t['tau'],12)
        self.assertEqual(t['entries'][1]['Q'],1)
        p = curves(r)
        out = analyze(p,[p,p],formal=False)
        self.assertEqual(out['selector_decision'],'SELECTED_WINDOW')
        self.assertEqual(out['top_frequency'],1)
        self.assertEqual(out['selected_window'],'11:15')

    def test_tau_tie_not_canonicalized(self):
        r = [0.0]*32
        r[10:14]=[0,1,1,0]
        self.assertEqual(fit_turn(r,10)['failure'],'TURN_TAU_TIE')

    def test_max_t_and_terminal_boundary(self):
        s = compute_rate_statistics(2,3,[1,2,3],[2,3,4])
        self.assertAlmostEqual(s['rate_SE_H'],1)
        self.assertAlmostEqual(s['rate_c95'],0.9)
        self.assertAlmostEqual(s['rate_LCB_H'],1.1)
        self.assertEqual(decide_terminal(1,0.8)[0],'SELECTED_WINDOW')
        self.assertEqual(decide_terminal(1,0.799)[0],'ABSTAIN_COMBINED_RANK_UNSTABLE')

    def test_nonfinite_and_bootstrap_count(self):
        p=curves([1.0]*32)
        with self.assertRaises(ValueError):
            analyze(p,[p,p])
        p[0][10]=math.nan
        with self.assertRaises(ValueError):
            analyze(p,[p,p],formal=False)


if __name__ == '__main__':
    unittest.main()
