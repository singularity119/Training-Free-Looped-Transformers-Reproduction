"""Torch-free tests of the new producer's generation and observability contract."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts/loopscope"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("followup_worker", SCRIPTS / "phase12_followup_worker.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        text = "".join("<" + row["role"] + ">" + row["content"] + "</turn>" for row in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return self.encode(text, add_special_tokens=False) if tokenize else text

    def encode(self, text, *, add_special_tokens=False):
        return list(map(ord, text))


class WorkerTests(unittest.TestCase):
    def test_frozen_sampling_and_budget_controls(self):
        options = worker.generation_options(38912)
        self.assertEqual({key: options[key] for key in
            ("do_sample", "temperature", "top_p", "top_k", "repetition_penalty")},
            {"do_sample": True, "temperature": .7, "top_p": .8, "top_k": 20, "repetition_penalty": 1.0})
        self.assertNotIn("presence_penalty", options)
        self.assertNotIn("presence_penalty_scope", options)
        self.assertEqual(options["eos_token_id"], [151645, 151643])
        for invalid in (8192, 40000, True):
            with self.assertRaises(ValueError):
                worker.generation_options(invalid)
        with self.assertRaises(ValueError):
            worker.generation_options(32768, minimum=32768)
        self.assertEqual(worker.generation_options(32768, synthetic=True, minimum=32768)["min_new_tokens"], 32768)

    def test_native_gpu_and_capacity_are_both_required(self):
        worker.require_h20_96g({"gpu": "NVIDIA H20", "total_memory_bytes": 96 * 2**30})
        for env in ({"gpu": "NVIDIA A100", "total_memory_bytes": 96 * 2**30},
                    {"gpu": "NVIDIA H20", "total_memory_bytes": 141 * 2**30}):
            with self.assertRaises(ValueError):
                worker.require_h20_96g(env)

    def test_actual_hf_processor_order_is_checked_and_restored(self):
        presence = worker.GeneratedOnlyPresencePenalty(3)
        temperature = type("TemperatureLogitsWarper", (), {})()
        topk, topp = type("TopKLogitsWarper", (), {})(), type("TopPLogitsWarper", (), {})()

        class Model:
            def _get_logits_processor(self):
                return self.processors

        model = Model()
        model.processors = [presence, temperature, topk, topp]
        with worker.audit_processor_order(model, presence) as proof:
            self.assertIs(model._get_logits_processor(), model.processors)
        self.assertTrue(proof["processor_order_verified"])
        self.assertNotIn("_get_logits_processor", model.__dict__)
        model.processors = [temperature, presence, topk, topp]
        with self.assertRaises(ValueError):
            with worker.audit_processor_order(model, presence):
                model._get_logits_processor()
        self.assertNotIn("_get_logits_processor", model.__dict__)

    def test_long_preflight_forces_caps_and_rejects_real_payload_fields(self):
        cases = worker.synthetic_cases([
            {"cell_key": "native", "max_new_tokens": 32768, "min_new_tokens": 32768, "prompt_tokens": 5419},
            {"cell_key": "fixed_t0_k3_l09", "max_new_tokens": 38912,
             "min_new_tokens": 38912, "prompt_tokens": 5419}])
        self.assertEqual([item[1]["max_new_tokens"] for item in cases], [32768, 38912])
        self.assertTrue(all(row["engineering_synthetic"] for row, _, _, _ in cases))
        self.assertEqual(cases[1][1]["seed"] - cases[0][1]["seed"], 64)
        with self.assertRaises(ValueError):
            worker.synthetic_cases([{"cell_key": "native", "max_new_tokens": 38912, "min_new_tokens": 64}])
        with self.assertRaises(ValueError):
            worker.synthetic_cases([{"cell_key": "native", "max_new_tokens": 64, "gold": "hidden"}])

    def test_synthetic_prompt_keeps_complete_native_wrapper(self):
        row = worker.synthetic_cases([{"cell_key": "native", "max_new_tokens": 64}])[0][0]
        result = worker.synthetic_prompt(row, FakeTokenizer(), 512, 64)
        self.assertGreaterEqual(result["prompt_token_length"], 512)
        self.assertTrue(result["prompt"].endswith("</turn><assistant>"))
        self.assertEqual(result["input_ids"], list(map(ord, result["prompt"])))

    def test_generation_progress_is_scalar_closed_and_idempotent(self):
        cuda = types.SimpleNamespace(max_memory_allocated=lambda: 123,
                                     max_memory_reserved=lambda: 456)
        torch = types.SimpleNamespace(cuda=cuda)
        planned = {"identity": "synthetic/a", "cell_key": "native", "rollout_id": "synthetic/a/rollout-000",
                   "seed": 7, "max_new_tokens": 32768}
        scores = object()
        with tempfile.TemporaryDirectory() as folder:
            progress = worker.GenerationProgress(torch, folder, 1, planned, 100, 96 * 2**30)
            for count in (0, 0, 1, 4095, 4096, 4096):
                self.assertIs(progress(types.SimpleNamespace(shape=(1, 100 + count)), scores), scores)
            files = sorted((Path(folder) / "generation-progress").glob("*.json"))
            self.assertEqual(len(files), 2)
            payload = json.loads(files[-1].read_text())
            self.assertEqual(payload["generated_prefix_tokens"], 4096)
            self.assertEqual(payload["peak_reserved_bytes"], 456)
            self.assertFalse(payload["target_gold_loaded"])
            self.assertNotIn("raw_completion", payload)
            self.assertNotIn("generated_token_ids", payload)

    def test_cli_separates_preflight_and_eight_card_formal(self):
        args = worker.parser().parse_args(["--model-dir", "model", "--output-dir", "out",
            "--world-size", "1", "--preflight-specs", "cases.json"])
        self.assertEqual(args.world_size, 1)
        self.assertEqual(args.preflight_specs, Path("cases.json"))
        self.assertEqual(worker.parser().parse_args(["--model-dir", "m", "--output-dir", "o"]).world_size, 8)


if __name__ == "__main__":
    unittest.main()
