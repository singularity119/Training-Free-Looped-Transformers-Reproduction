"""Targeted hierarchy, joint draw and empty-stratum checks."""
import random
import unittest

import numpy as np

from tflt.loopscope.phase13_2.aggregation import aggregate


class AggregationTest(unittest.TestCase):
    def setUp(self):
        self.meta = {
            "membership": {
                "a": {"benchmark": "first", "stratum": "x"},
                "b": {"benchmark": "first", "stratum": "x"},
                "c": {"benchmark": "first", "stratum": "y"},
                "d": {"benchmark": "second", "stratum": "z"},
            },
            "fixed_strata": {"first": ["x", "y"], "second": ["z"]},
        }
        self.data = {"g": {"P0": {}, "Panswer": {}}}
        for identity, value in zip("abcd", [0., 2., 10., 20.]):
            self.data["g"]["P0"][identity] = np.full((2, 33), value)
            self.data["g"]["Panswer"][identity] = np.full((2, 33), value + 1.)

    def test_macro_and_joint_draw(self):
        result = aggregate(self.data, self.meta, "abcd", [("g", "P0"), ("g", "Panswer")], replicates=7, seed=3)
        self.assertEqual(result["first"]["channels"]["g/P0"]["point"][0, 0], 5.5)
        self.assertEqual(result["combined"]["channels"]["g/P0"]["point"][0, 0], 12.75)
        p0 = result["combined"]["channels"]["g/P0"]["bootstrap"]
        pa = result["combined"]["channels"]["g/Panswer"]["bootstrap"]
        np.testing.assert_array_equal(pa - p0, np.ones_like(p0))
        rng = random.Random(3)
        expected = []
        for _ in range(7):
            x = sum([0., 2.][rng.randrange(2)] for _ in range(2)) / 2
            rng.randrange(1)
            rng.randrange(1)
            expected.append(((x + 10.) / 2 + 20.) / 2)
        np.testing.assert_array_equal(p0[:, 0, 0], expected)

    def test_empty_fixed_stratum_does_not_reweight(self):
        result = aggregate(self.data, self.meta, "abd", [("g", "P0")], replicates=2)
        self.assertFalse(result["first"]["estimable"])
        self.assertEqual(result["first"]["missing_strata"], ["y"])
        self.assertTrue(result["second"]["estimable"])
        self.assertFalse(result["combined"]["estimable"])
        self.assertEqual(result["combined"]["channels"], {})


if __name__ == "__main__":
    unittest.main()
