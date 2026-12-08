"""Independent CPU checks. Put the packaged historical runtime/src on PYTHONPATH."""
import itertools
import random
import unittest
from unittest.mock import patch

import torch

from sfa_runtime import initial_direction, make_runtime, question_seed
from tflt.loopscope.phase11_adapter import generation_forward_context, generation_token_metadata
from tflt.loopscope.phase11_runtime import Phase11Runtime, validate_calls
from tflt.loopscope.phase13_gpqa_retest import loop_config
from tflt.wrapper import LoopBlockEntryWrapper


BENCH = "gpqa"
ID = "synthetic:one"
TOKENS = [90, 10, 22, 11, 99]
MASK = [1, 1, 0, 1, 1]
VALID = (1, 3)


def cell(policy="current_t", m=1, strength=1.):
    return dict(direction_estimator="sfa_power", policy=policy, k=2, m=m, strength=strength)


def residual():
    return torch.tensor([[[120., 40., -50.], [4., -2., 1.], [-90., 30., 4.],
                          [-1., 3., 4.], [0., 85., -42.]]], dtype=torch.bfloat16)


def reference(rows, m, seed):
    # Dense scalar sums on a small matrix independently check both matvecs.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(rows.shape[1], generator=generator, dtype=torch.float32).double()
    q = q / q.norm()
    for _ in range(m):
        dots = [sum(a * b for a, b in zip(r, q)) for r in rows.double()]
        q = sum(r * dot for r, dot in zip(rows.double(), dots))
        q = q / q.norm()
    return q.float()


def expected_update(raw, q, position, strength):
    if q is None:
        return raw
    out = raw.clone()
    x = raw[0, position].float()
    out[0, position] = (x - strength * torch.dot(q, x) * q).to(dtype=raw.dtype)
    return out


class Cache:
    def __init__(self):
        self.length = 0

    def get_seq_length(self):
        return self.length

    def crop(self, length):
        self.length = length


class Layer:
    """Torch residual operator that records the stash input and synthetic cache."""
    def __init__(self, update_cache=False):
        self.update_cache = update_cache
        self.trace = []

    def __call__(self, x, past_key_values, use_cache):
        before = None if past_key_values is None else past_key_values.length
        self.trace.append((x.clone(), before))
        if use_cache and self.update_cache:
            past_key_values.length += x.shape[1]
        return x + .17 * x.roll(1, dims=-1) + .25


class CPUModel:
    def __init__(self, block):
        self.block = block

    def forward(self, input_ids, past_key_values=None, use_cache=True):
        cache = past_key_values if past_key_values is not None else Cache()
        x = residual().float() if input_ids.shape[1] > 1 else torch.tensor([[[2., -1., 3.]]])
        self.block(x, past_key_values=cache, use_cache=use_cache)
        return {"past_key_values": cache}


class SFATests(unittest.TestCase):
    def test_all_16_cells_against_independent_reference(self):
        mask = generation_token_metadata(TOKENS, MASK, special_ids=[90], pad_token_id=99)
        self.assertEqual((mask["position"], mask["valid_positions"]), (3, VALID))
        rng_before, python_rng = torch.get_rng_state(), random.getstate()
        seed = question_seed(BENCH, ID)
        self.assertNotEqual(seed, question_seed(BENCH, ID + "2"))
        self.assertNotEqual(seed, question_seed("bbh", ID))
        initial = initial_direction(3, seed, "cpu")
        torch.testing.assert_close(initial.norm(), torch.tensor(1.))
        t1s = {}
        for policy, m, strength in itertools.product(
                ["fixed_t0", "current_t"], [1, 2], [.1, .5, .9, 1.]):
            with self.subTest(policy=policy, m=m, strength=strength):
                runtime = make_runtime(cell(policy, m, strength), BENCH)
                # Any hidden diagnostic SVD breaks the test.
                with patch.object(torch.linalg, "svd", side_effect=AssertionError("unexpected SVD")):
                    with runtime.question(ID, mask["position"], mask["valid_positions"], TOKENS):
                        with runtime.forward_context("prefill", len(TOKENS)):
                            r0 = residual()
                            q0 = reference(r0[0, list(VALID)], m, seed)
                            output0 = runtime(r0, 0)
                            torch.testing.assert_close(runtime.directions[0], q0, atol=2e-6, rtol=2e-6)
                            self.assertTrue(torch.equal(output0, expected_update(
                                r0, q0 if policy == "current_t" else None, 3, strength)))
                            # Later block input depends on the t0 intervention.
                            r1 = (r0.float() + output0.float().roll(1, dims=-1) * .5).to(r0.dtype)
                            q1 = reference(r1[0, list(VALID)], m, seed) if policy == "current_t" else q0
                            output1 = runtime(r1, 1)
                            self.assertTrue(torch.equal(output1, expected_update(r1, q1, 3, strength)))
                            keys = [0, 1] if policy == "current_t" else [0]
                            self.assertEqual(sorted(runtime.directions), keys)
                            if policy == "current_t":
                                torch.testing.assert_close(runtime.directions[1], q1, atol=2e-6, rtol=2e-6)
                                t1s[m, strength] = runtime.directions[1].clone()
                        raw = torch.tensor([[[1., 3., 4.]]])
                        for _ in range(2):
                            with runtime.forward_context("decode", 1):
                                used = [q0 if policy == "current_t" else None, q1]
                                for t, q in enumerate(used):
                                    out = runtime(raw, t)
                                    torch.testing.assert_close(out, expected_update(raw, q, 0, strength))
                                    if q is not None and strength == 1.:
                                        self.assertLess(abs(float(out.flatten() @ q)), 3e-6)
                                        self.assertGreater(float(out.norm()), .1)
                    self.assertEqual(validate_calls(runtime), 3)
                    d = runtime.compact_summary()
                    self.assertEqual(d["seed"], seed)
                    self.assertEqual((d["fit_count"], d["decode_refits"]), (len(keys), 0))
                    self.assertEqual(d["fit_error_count"], 0)
                    self.assertTrue(d["bank_released"])
                    self.assertGreater(d["direction_wall_ms"], 0)
                    self.assertIsNone(d["direction_gpu_event_ms"])
                    self.assertEqual((d["prefill_position"], d["decode_positions"]), (3, [0]))
                    self.assertEqual(d["non_target_max_change"], 0)
                    for kind, n in (("prefill", 1), ("decode", 2)):
                        counters = d["calls_by_kind_and_t"][kind]
                        self.assertEqual([s["uses"] for s in counters],
                                         [n if policy == "current_t" else 0, n])
                        self.assertEqual([s["fits"] for s in counters],
                                         [1, int(policy == "current_t")] if kind == "prefill" else [0, 0])
        self.assertFalse(torch.allclose(t1s[1, .1], t1s[1, 1.]))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))
        self.assertEqual(random.getstate(), python_rng)

    def test_question_bank_resets_after_degenerate_and_valid_prefills(self):
        rt = make_runtime(cell(), BENCH)
        for value in (0., float("nan"), float("inf")):
            with self.assertRaisesRegex(RuntimeError, "synthetic:one"):
                with rt.question(ID, 0, (0,)):
                    with rt.forward_context("prefill", 1):
                        rt(torch.full((1, 1, 3), value), 0)
            summary = rt.compact_summary()
            self.assertTrue(summary["bank_released"])
            self.assertEqual(summary["fit_error_count"], 1)
            error = summary["fit_errors"][0]
            self.assertEqual((error["bench"], error["identity"], error["t"]), (BENCH, ID, 0))
            self.assertTrue(error["reason"])
        for identity in (ID, ID + "other", ID):
            with rt.question(identity, 3, VALID, TOKENS):
                self.assertEqual(rt.directions, {})
                self.assertEqual(rt.fit_metadata, {})
                with rt.forward_context("prefill", 5):
                    rt(residual(), 0)
                    rt(residual(), 1)
                    torch.testing.assert_close(rt.directions[0], reference(
                        residual()[0, list(VALID)], 1, question_seed(BENCH, identity)))
            self.assertTrue(rt.compact_summary()["bank_released"])
            self.assertEqual(rt.compact_summary()["fit_error_count"], 0)

    def test_historical_wrapper_cache_first_and_full_decode(self):
        for policy in ("fixed_t0", "current_t"):
            c = cell(policy, 2, .9)
            rt = make_runtime(c, BENCH)
            config = loop_config(c, rt)
            self.assertEqual((config.window, config.iteration_mode, config.k,
                              config.cache_strategy, config.decode_mode),
                             ((15, 18), "block", 2, "first", "full"))
            layers = [Layer(i == 0) for i in range(4)]
            model = CPUModel(LoopBlockEntryWrapper(layers, config))
            with generation_forward_context(model, rt, ID, TOKENS, MASK, [90], 99) as history:
                cache = model.forward(torch.tensor([TOKENS]))["past_key_values"]
                for i in range(2):
                    model.forward(torch.tensor([[70 + i]]), past_key_values=cache)
            self.assertEqual([(h["cache_length_before"], h["cache_length_after"])
                              for h in history["forwards"]], [(0, 5), (5, 6), (6, 7)])
            for layer in layers:
                self.assertEqual(len(layer.trace), 9)
            first_layer = layers[0].trace
            self.assertEqual([v for _, v in first_layer], [None, None, 0, 5, 5, 5, 6, 6, 6])
            for i in (0, 3, 6):
                # Original-input stash is the third pass in each forward.
                self.assertTrue(torch.equal(first_layer[i][0], first_layer[i+2][0]))
                self.assertFalse(torch.equal(first_layer[i][0], first_layer[i+1][0]))
            self.assertEqual(validate_calls(rt), 3)

    def test_default_historical_svd_and_sfa_whitelist(self):
        for policy in ("fixed_t0", "current_t"):
            c = dict(policy=policy, k=2, strength=.5)
            for cfg in (c, dict(c, direction_estimator="svd")):
                runtime = make_runtime(cfg, BENCH)
                self.assertIs(type(runtime), Phase11Runtime)
                with patch.object(torch.linalg, "svd", wraps=torch.linalg.svd) as svd:
                    with runtime.question(ID, 3, VALID, TOKENS):
                        with runtime.forward_context("prefill", 5):
                            for t in (0, 1):
                                runtime(residual(), t)
                self.assertEqual(svd.call_count, 1 if policy == "fixed_t0" else 2)
        for key, value in (("policy", "lag1"), ("k", 3), ("m", 0), ("m", 3),
                           ("m", True), ("strength", 0.), ("strength", .7)):
            with self.assertRaises(ValueError):
                make_runtime(dict(cell(), **{key: value}), BENCH)


if __name__ == "__main__":
    unittest.main(verbosity=2)
