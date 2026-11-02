import math
import unittest
from unittest.mock import patch

from tflt.loopscope.phase13_runtime import spectral_weights

try:
    import torch
except ImportError:
    torch = None


class SpectrumTests(unittest.TestCase):
    def test_full_spectrum_threshold_and_scales(self):
        for scale in (1e-8, 1, 1e8):
            a, tau, weights = spectral_weights([10*scale, 9*scale, scale])
            self.assertAlmostEqual(tau / scale, 19/3)
            self.assertEqual(sum(w > 0 for w in weights), 2)
            self.assertEqual(weights[-1], 0)
            self.assertAlmostEqual(a, .1)
        _, tau, weights = spectral_weights([10, 9, 8, 7, 6, 5])
        self.assertAlmostEqual(tau, sum(max(s-tau, 0) for s in [10, 9, 8, 7, 6, 5]))
        self.assertGreater(sum(w > 0 for w in weights), 2)

    def test_zero_rank_one_gamma_zero_and_near_ties(self):
        self.assertEqual(spectral_weights([0, 0]), (0, 0, [0, 0]))
        self.assertEqual(spectral_weights([4]), (.5, 2, [.5]))
        self.assertEqual(spectral_weights([4, 2])[2], [.5, 0])
        self.assertEqual(spectral_weights([4, 2], gamma=0)[2], [0, 0])
        for gap in (0, 1e-6, 1e-3):
            self.assertAlmostEqual(spectral_weights([1, 1-gap])[0], gap)
        with self.assertRaises(ValueError):
            spectral_weights([math.nan])


@unittest.skipIf(torch is None, "torch unavailable; real tensor tests require existing torch environment")
class TensorTests(unittest.TestCase):
    def test_cross_step_directions_and_question_cleanup(self):
        from tflt.loopscope.phase13_runtime import Phase13Runtime
        runtime = Phase13Runtime("LoopK2", detailed=True)
        base = torch.diag(torch.tensor([10., 2., 1.]))
        angle = math.pi / 3
        rotation = torch.tensor([[math.cos(angle), -math.sin(angle), 0.],
                                 [math.sin(angle), math.cos(angle), 0.], [0., 0., 1.]])
        for name, second, cosine in (("same", base, 1.), ("rotated", base @ rotation.T, .5),
                                     ("tie", torch.diag(torch.tensor([10., 10., 1.])), None)):
            with runtime.question(name, 2, (0, 1, 2)):
                self.assertIsNone(runtime._t0_spectrum)
                with runtime.forward_context("prefill", 3):
                    runtime(base.unsqueeze(0), 0)
                    runtime(second.unsqueeze(0), 1)
                self.assertIsNone(runtime._t0_spectrum)
            result = runtime.summary()["cross_step_t0_t1"]
            self.assertEqual(result["head_rank"], 1)
            self.assertEqual(result["t0_active_rank_gamma1"], 1)
            if cosine is None:
                self.assertIsNone(result["top1_abs_cos"])
                self.assertIsNone(result["head_principal_angles_radians"])
                self.assertEqual(result["t1_active_rank_gamma1"], 2)
            else:
                self.assertAlmostEqual(result["top1_abs_cos"], cosine, places=5)
                self.assertAlmostEqual(result["head_principal_angles_radians"][0],
                                       0 if name == "same" else angle, places=5)
                self.assertAlmostEqual(runtime.summary()["prefill"][1]["detail"]["top1_abs_cos"], 1., places=5)
            self.assertIsNone(runtime._t0_spectrum)
        plain = Phase13Runtime("LoopK2")
        with plain.question("ordinary", 2, (0, 1, 2)), plain.forward_context("prefill", 3):
            for t in (0, 1):
                plain(base.unsqueeze(0), t)
        self.assertNotIn("cross_step_t0_t1", plain.summary())

    def test_local_filter_matched_norm_and_tail(self):
        from tflt.loopscope.phase13_runtime import apply_filter, fit_spectrum
        matrix = torch.diag(torch.tensor([10., 9., 1.]))
        s, vh = fit_spectrum(matrix)
        weights = torch.tensor(spectral_weights(s.tolist())[2])
        full = torch.stack([apply_filter(row, vh, weights) for row in matrix])
        self.assertTrue(torch.allclose(torch.linalg.svdvals(full), torch.tensor([19/3, 19/3, 1.])))
        local = matrix.clone()
        local[0] = apply_filter(matrix[0], vh, weights)
        self.assertTrue(torch.equal(local[1:], matrix[1:]))
        self.assertFalse(torch.allclose(torch.linalg.svdvals(local), torch.linalg.svdvals(full)))
        target = torch.tensor([2., 3., 4.])
        b = apply_filter(target, vh, weights)
        mn = apply_filter(target, vh, weights, True)
        self.assertTrue(torch.allclose(b.norm(), mn.norm()))
        self.assertTrue(torch.allclose(mn / target, (mn / target)[0].expand(3)))
        self.assertTrue(torch.equal(apply_filter(torch.zeros(3), vh, weights, True), torch.zeros(3)))
        self.assertTrue(torch.equal(apply_filter(target, vh, torch.zeros(3)), target))
        for gap in (0, 1e-6, 1e-3):
            s, v = fit_spectrum(torch.diag(torch.tensor([1., 1-gap])))
            effective = spectral_weights(s.tolist())[0]
            actual = apply_filter(torch.tensor([1., 1.]), v[:1], torch.tensor([effective]))
            self.assertLessEqual(float((actual - torch.ones(2)).norm()), gap + 32*torch.finfo(torch.float32).eps)

    def test_real_bank_dtype_isolation_decode_no_fit(self):
        from tflt.loopscope.phase13_runtime import Phase13Runtime
        from tflt.loopscope.phase11_adapter import generation_token_metadata
        metadata = generation_token_metadata([0, 3, 4, 5, 9], [1, 1, 0, 1, 1], [9], 0)
        self.assertEqual(metadata["valid_positions"], (1, 3))
        for arm in ("LoopK2", "C2", "A", "B", "B-MN"):
            runtime = Phase13Runtime(arm, detailed=True)
            for question in ("one", "two"):
                with runtime.question(question, **metadata):
                    self.assertEqual(runtime.bank, {})
                    delta = torch.tensor([[[5., 2., 1.], [10., 2., 0.], [8., 9., 7.],
                                           [1., 9., 2.], [3., 3., 3.]]], dtype=torch.bfloat16)
                    with runtime.forward_context("prefill", 5):
                        for t in (0, 1):
                            result = runtime(delta * (t+1), t)
                            self.assertEqual(result.dtype, delta.dtype)
                            self.assertTrue(torch.equal(result[:, [0, 1, 2, 4]], (delta*(t+1))[:, [0, 1, 2, 4]]))
                            if arm == "LoopK2":
                                self.assertTrue(torch.equal(result, delta*(t+1)))
                    frozen = {t: (v.clone(), c.clone()) for t, (v, c) in runtime.bank.items()}
                    with patch("tflt.loopscope.phase13_runtime.fit_spectrum", side_effect=AssertionError("decode SVD")), \
                         patch("tflt.loopscope.phase11_runtime._fit_direction", side_effect=AssertionError("legacy decode SVD")):
                        for _ in range(3):
                            with runtime.forward_context("decode", 1):
                                for t in (0, 1):
                                    runtime(torch.ones(1, 1, 3, dtype=torch.bfloat16), t)
                    for t, (v, c) in frozen.items():
                        self.assertTrue(torch.equal(v, runtime.bank[t][0]))
                        self.assertTrue(torch.equal(c, runtime.bank[t][1]))
                summary = runtime.summary()
                self.assertTrue(summary["bank_released"])
                self.assertEqual(summary["fit_count"], 2)
                self.assertEqual(len(summary["prefill"]), 2)
                self.assertEqual(summary["decode"]["0"]["count"], 3)
                self.assertEqual(summary["identity"], question)

    def test_legacy_c2_exact_and_zero_contract(self):
        from tflt.loopscope.phase13_runtime import Phase13Runtime
        from tflt.loopscope.phase11_runtime import Phase11Runtime
        old, new = Phase11Runtime("current_t", 2, .5), Phase13Runtime("C2")
        delta = torch.tensor([[[10., 2., 1.], [1., 9., 2.]]])
        with old.question("q", 1, (0, 1)), new.question("q", 1, (0, 1)):
            for kind, value in (("prefill", delta), ("decode", delta[:, :1])):
                with old.forward_context(kind, value.shape[1]), new.forward_context(kind, value.shape[1]):
                    for t in (0, 1):
                        self.assertTrue(torch.equal(old(value, t), new(value, t)))
        for arm in ("A", "B", "B-MN", "LoopK2"):
            runtime = Phase13Runtime(arm, detailed=True)
            with runtime.question("zero", 1, (0, 1)), runtime.forward_context("prefill", 2):
                for t in (0, 1):
                    self.assertTrue(torch.equal(runtime(torch.zeros_like(delta), t), torch.zeros_like(delta)))
            self.assertIsNone(runtime.summary()["prefill"][0]["detail"]["top1_abs_cos"])
        runtime = Phase13Runtime("C2")
        with self.assertRaisesRegex(ValueError, "nonzero energy"):
            with runtime.question("zero", 1, (0, 1)), runtime.forward_context("prefill", 2):
                runtime(torch.zeros_like(delta), 0)

    def test_nonfinite_and_wrong_order_fail(self):
        from tflt.loopscope.phase13_runtime import Phase13Runtime
        runtime = Phase13Runtime("B")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            with runtime.question("q", 0, (0,)), runtime.forward_context("prefill", 1):
                runtime(torch.full((1, 1, 2), float("inf")), 0)
        with self.assertRaisesRegex(RuntimeError, "ordered"):
            with runtime.question("q", 0, (0,)), runtime.forward_context("prefill", 1):
                runtime(torch.ones(1, 1, 2), 1)


if __name__ == "__main__":
    unittest.main()
