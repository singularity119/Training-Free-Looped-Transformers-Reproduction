"""Synthetic membership/scheduler tests; never load real data locally."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src/tflt/loopscope" / (name + ".py"))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


class EpochTest(unittest.TestCase):
    def test_full_coverage_and_tail(self):
        loader = module("phase14_distributed_data")
        train = list(range(124619))
        ranks = [loader.rank_update_batches(train, rank, 16, full_epoch=True)[1] for rank in range(16)]
        reconstructed = [value for step in range(487) for rank in ranks for value in rank[step]]
        self.assertEqual(reconstructed, train)
        self.assertEqual([len(rank[-1]) for rank in ranks], [13] * 11 + [12] * 5)
        self.assertTrue(all(len(batch) == 16 for rank in ranks for batch in rank[:-1]))
        # Unequal-token local objectives plus SUM gradients recover the global mean.
        counts = [sum(value % 7 + 1 for value in rank[-1]) for rank in ranks]
        denom = sum(counts)
        p = .3
        distributed = sum(2 * count * (p - rank / 17) / denom for rank, count in enumerate(counts))
        reference = sum(2 * (value % 7 + 1) * (p - rank / 17) / denom
                        for rank, batches in enumerate(ranks) for value in batches[-1])
        self.assertAlmostEqual(distributed, reference, places=14)

    def test_schedule(self):
        rates = module("phase14_loss").lr_sequence(124619, 1e-5, 256)
        self.assertEqual(len(rates), 487)
        self.assertEqual(rates[0], 0)
        self.assertEqual(rates[14], 1e-5)
        self.assertEqual(rates[-1], 0)
        self.assertTrue(all(a < b for a, b in zip(rates[:14], rates[1:15])))
        self.assertTrue(all(a > b for a, b in zip(rates[14:-1], rates[15:])))


if __name__ == "__main__":
    unittest.main()
