"""CPU contract check on random small Qwen3.5 weights and synthetic ASCII IDs.

Run using the project's Transformers 5.3 / Torch 2.10 CPU environment with
REPLAY_FROZEN pointing to the original SFA package. No benchmark input needed.
"""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

import replay as rp


class Tokenizer:
    all_special_ids = [0, 126, 127]
    pad_token_id, eos_token_id = 0, 127

    def encode(self, text, add_special_tokens=False):
        return [128 if ch == "Ω" else ord(ch) for ch in text.replace(" (A", "Ω")]

    def decode(self, ids, **kwargs):
        return "".join(" (A" if i == 128 else chr(i) for i in ids)


def small_model():
    torch.manual_seed(19)
    text = dict(num_hidden_layers=20, hidden_size=32, intermediate_size=48,
                num_attention_heads=4, num_key_value_heads=2, vocab_size=160, head_dim=8,
                linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
                linear_num_value_heads=2, linear_conv_kernel_dim=4,
                rope_parameters=dict(rope_type="default", rope_theta=10000,
                                     mrope_section=[1, 1, 2], partial_rotary_factor=1.))
    vision = dict(depth=1, hidden_size=32, out_hidden_size=32, num_heads=2,
                  intermediate_size=48, num_position_embeddings=16)
    config = Qwen3_5Config(text_config=text, vision_config=vision, attn_implementation="sdpa")
    return Qwen3_5ForConditionalGeneration(config).eval()


class TestReplay(unittest.TestCase):
    def test_sequential_publication_and_interruption(self):
        anchor = {"status": "truncated"}
        source = dict(generated_ids=[8], truncated=True, outcome="U", anchor=anchor)
        row = dict(panel_index=0, identity="write-test", benchmark="synthetic", input_ids=[1],
                   gold="A", choice_labels=["A", "B"], sources={s: source for s in ("native","k2","sfa")})
        fork = rp.divergence([8], [8])
        plan, missing = rp.event_plan(anchor, fork, "native")
        rec = dict(schema_version=1, panel_index=0, identity=row["identity"], benchmark=row["benchmark"],
                   arm="native", history="native", gold="A", choice_labels=row["choice_labels"],
                   historical_status="U", input_ids=[1], generated_ids=[8], truncated=True,
                   prefill_count=1, decode_count=0, fork=fork, anchor=anchor, missing_events=missing)
        rec["events"] = [dict(consumed=0, labels=plan[0], prediction_position=0,
            vectors={"entry": "e0_entry", "native_exit": "e0_native_exit"},
            options=dict(method="single_token_logprob", token_ids={"A":[4],"B":[5]},
                         surfaces={"A":"A","B":"B"}, scores={"A":-3.,"B":-5.}, margin=2.))]
        arrays = {name: np.arange(2560, dtype=np.float32) for name in rec["events"][0]["vectors"].values()}
        with tempfile.TemporaryDirectory() as mount:
            mount = Path(mount)
            path = mount / "native__native.json"
            original_open, savez = Path.open, np.savez_compressed
            completed_writes = []
            fail_suffix = [".npz"]

            class Sequential:
                def __init__(self, p, stream, mode):
                    self.p, self.stream, self.mode = p, stream, mode

                def read(self, size=-1):
                    return self.stream.read(size)

                def write(self, data):
                    if fail_suffix and self.p.suffix == fail_suffix[0]:
                        fail_suffix.pop()
                        self.stream.write(data[:len(data)//2])
                        raise OSError("injected incomplete sequential object")
                    return self.stream.write(data)

                def __enter__(self):
                    return self

                def __exit__(self, typ, *exc):
                    self.stream.close()
                    if self.mode == "wb" and typ is None:
                        completed_writes.append(self.p.name)

                def seek(self, *args):
                    raise AssertionError("seek on mounted object")

                def tell(self):
                    raise AssertionError("tell on mounted object")

            def open_checked(p, mode="r", *args, **kwargs):
                if p.parent != mount:
                    return original_open(p, mode, *args, **kwargs)
                self.assertIn(mode, {"rb", "wb"})
                return Sequential(p, original_open(p, mode, *args, **kwargs), mode)

            def local_save(p, **values):
                self.assertNotEqual(p.parent, mount)
                return savez(p, **values)

            with patch.object(Path, "open", open_checked), patch.object(np, "savez_compressed", local_save), \
                 patch.object(rp.os, "replace", side_effect=AssertionError("replace on mount")), \
                 patch.object(rp.os, "rename", side_effect=AssertionError("rename on mount")), \
                 patch.object(rp.os, "fsync", side_effect=AssertionError("fsync on mount")):
                for suffix in (".npz", ".json"):
                    if suffix == ".json":
                        fail_suffix.append(suffix)
                    with self.assertRaisesRegex(OSError, "injected"):
                        rp.publish_record(path, row, "native", "native", rec, arrays)
                    self.assertFalse(rp.completed_record(path, row, "native", "native"))
                rp.publish_record(path, row, "native", "native", rec, arrays)
                self.assertEqual(completed_writes[-2:], ["native__native.npz", "native__native.json"])
                self.assertTrue(rp.completed_record(path, row, "native", "native"))
                with self.assertRaisesRegex(ValueError, "differs"):
                    rp.completed_record(path, dict(row, identity="wrong"), "native", "native")
                marker = mount / "verified.json"
                rp.publish_json(marker, {"verified": 1})
                self.assertEqual(json.loads(marker.read_bytes()), {"verified": 1})
                rp.check_output_mount(mount)
                self.assertEqual(completed_writes[-2:], ["writer_probe.npz", "writer_probe.json"])
                rp.publish_json(marker, {0: ("a", 2)})
                self.assertEqual(json.loads(marker.read_bytes()), {"0": ["a", 2]})

    def test_cpu_replay(self):
        torch.set_num_threads(1)
        tok, model = Tokenizer(), small_model()
        prompt = tok.encode("Question") + [126]
        ids = {s: tok.encode(t) + [127] for s, t in
               (("native", "Answer: (C)"), ("k2", "Answer: (A)"), ("sfa", "Answer: (B)"))}
        row = dict(identity="synthetic", benchmark="synthetic", panel_index=0,
                   input_ids=prompt, choice_labels=list("ABCD"), gold="B")
        row["sources"] = {s: dict(generated_ids=v, truncated=False, outcome="C" if s == "sfa" else "W",
            anchor=asdict(rp.locate_answer(tok, v, allowed_letters="ABCD", terminal_token_ids=[127])))
            for s, v in ids.items()}
        f = rp.divergence(ids["k2"], ids["sfa"])
        row["first_divergence"] = dict(status="diverged", token_index=f["token_index"])
        outputs = {}
        for arm, history in rp.ARMS:
            rec, arrays = rp.analyze_replay(model, tok, row, arm, history, device="cpu")
            outputs[arm, history] = rec, arrays
            events = {s: e for e in rec["events"] for s in e["labels"]}
            assert events["P0"]["target_position"] == len(prompt) - 2
            assert events["P0"]["prediction_position"] == len(prompt) - 1
            assert events["Pans"]["forced_next_id"] == ids[history][row["sources"][history]["anchor"]["token_index"]]
            assert rec["decode_count"] == len(ids[history]) - 1
            if history == "k2":
                self.assertEqual(events["Pans"]["options"]["method"], "continuation_logprob")
            if arm == "sfa":
                for e in rec["events"]:
                    vectors = {k: arrays[v] for k, v in e["vectors"].items()}
                    for t, start in enumerate(("entry", "after_t0")):
                        np.testing.assert_array_equal(vectors[f"after_t{t}"],
                            vectors[start] + .5 * vectors[f"residual_after_t{t}"])
                self.assertEqual(rec["sfa"]["fit_count"], 2)
        for arm in ("k2", "sfa"):
            aa, bb = (outputs[arm, h] for h in ("k2", "sfa"))
            x, y = (next(e for e in z[0]["events"] if "fork" in e["labels"]) for z in (aa, bb))
            for name in x["vectors"]:
                np.testing.assert_array_equal(aa[1][x["vectors"][name]], bb[1][y["vectors"][name]])
            self.assertEqual(x["fork_logprobs"], y["fork_logprobs"])
        # Exercise the five real SFA/native record schemas through production
        # publication and readback. Only the tiny model's feature width changes.
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for (arm, history), (record, observed) in outputs.items():
                path = directory / f"{arm}__{history}.json"
                full_width = {k: np.resize(v, 2560) for k, v in observed.items()}
                rp.publish_record(path, row, arm, history, record, full_width)
                self.assertTrue(rp.completed_record(path, row, arm, history))
            proof = rp.check_shared_prefixes(directory, row)
            self.assertEqual(proof["paths"], 5)
        # A candidate branch must leave the next archived state identical.
        # Use an all-single-token candidate path as the independent control.
        with patch.object(rp, "candidate_format", return_value={
                "mode": "test", "short": {v: v for v in "ABCD"}, "full": {v: v for v in "ABCD"}}):
            rec2, arrays2 = rp.analyze_replay(model, tok, row, "sfa", "k2", device="cpu")
        rec, arrays = outputs["sfa", "k2"]
        for e, e2 in zip(rec["events"], rec2["events"]):
            self.assertEqual(e["forced_next_logprob"], e2["forced_next_logprob"])
        for key in arrays:
            np.testing.assert_array_equal(arrays[key], arrays2[key])
        self.assertEqual(rp.divergence([1, 2], [1])["status"], "strict_prefix")
        self.assertEqual(rp.divergence([1, 2], [1, 2])["status"], "identical")


if __name__ == "__main__":
    unittest.main()
