import math
import unittest

from tflt.loopscope.phase14_loss import (
    calibrated_beta, lr_sequence, normalized_objective,
    select_prompt_positions, shortest_token_prefix,
)


class Phase14LossLogicTests(unittest.TestCase):
    def test_prompt_mask_specials_and_even_sampling(self):
        self.assertEqual(select_prompt_positions([0, 1, 9, 2, 3, 4], [0, 1, 1, 1, 1, 1], 5, {9}, 2), [1, 4])
        self.assertEqual(select_prompt_positions([1], [1], 1, set()), [0])
        with self.assertRaises(ValueError):
            select_prompt_positions([9], [1], 1, {9})

    def test_complete_prefix_overshoot(self):
        self.assertEqual(shortest_token_prefix([4, 7, 3], 10), (2, 11))
        self.assertEqual(shortest_token_prefix([4, 6, 3], 10), (2, 10))

    def test_schedule_endpoints_and_small_smoke(self):
        rates = lr_sequence(3200, 1e-4)
        self.assertEqual(len(rates), 100)
        self.assertEqual(rates[:3], [0, 5e-5, 1e-4])
        self.assertEqual(rates[-1], 0)
        self.assertTrue(all(a >= b for a, b in zip(rates[2:], rates[3:])))
        self.assertEqual(lr_sequence(1, 1e-4), [1e-4])
        self.assertEqual(lr_sequence(33, 1e-4), [1e-4, 0])

    def test_unequal_microbatches_and_ddp_global_denominators(self):
        expected = (7 + 11) / 13 + 0.1 * (2 + 3) / 6
        summed = sum(normalized_objective(c, r, 13, 6, 0.1) for c, r in [(7, 2), (11, 3)])
        self.assertAlmostEqual(expected, summed)
        averaged_ddp = sum(normalized_objective(c, r, 13, 6, 0.1, 2) for c, r in [(7, 2), (11, 3)]) / 2
        self.assertAlmostEqual(expected, averaged_ddp)

    def test_calibration_no_epsilon(self):
        self.assertEqual(calibrated_beta(4, 2, 0.1), 0.2)
        for invalid in [0, math.nan, math.inf]:
            with self.assertRaises(ValueError):
                calibrated_beta(4, invalid, 0.1)


if __name__ == "__main__":
    unittest.main()
