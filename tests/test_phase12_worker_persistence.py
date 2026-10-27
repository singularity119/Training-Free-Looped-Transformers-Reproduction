"""CPU checks for interrupted-worker recovery from individually closed records."""
import json
from pathlib import Path
import signal
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/loopscope"))
import phase12_worker as worker
import run_phase11_accuracy
from tflt.loopscope import phase12_pipeline as pipeline


class WorkerPersistenceTests(unittest.TestCase):
    def test_closed_record_preserves_raw_unicode_special_tokens_and_progress(self):
        record = {"identity": "artificial/题", "cell_key": "native", "status": "OK",
            "raw_completion": "Reason\nAnswer: (A)\n", "generated_token_ids": [17, 29, 151645],
            "input_token_ids": [151644, 3, 151645],
            "generated_text_with_special_tokens": "答案<|im_end|>",
            "extraction": {"extraction_status": "ok", "kind": "option", "value": "A"}}
        progress = {"completed": 1, "assigned_count": 2, "elapsed_seconds": 1.5,
                    "generated_tokens": 3, "rank": 8, "packing": 2, "slot": 1}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            worker.persist_record(root, 1, record, progress)
            raw = (root / "records/record-000001.jsonl").read_text()
            self.assertEqual(len(raw.splitlines()), 1)
            self.assertEqual(json.loads(raw), record)
            self.assertEqual(json.loads((root / "progress/progress-000001.json").read_text()), progress)
            # A second write may not overwrite an already recoverable original.
            with self.assertRaises(FileExistsError):
                worker.persist_record(root, 1, {**record, "raw_completion": "replacement"}, {})
            self.assertEqual(json.loads((root / "records/record-000001.jsonl").read_text()), record)
            self.assertEqual(json.loads((root / "progress/progress-000001.json").read_text()), progress)

    def test_serialization_failure_does_not_create_partial_record(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                worker.persist_record(root, 1, {"invalid": float("nan")}, {})
            self.assertFalse((root / "records/record-000001.jsonl").exists())

    def test_termination_handlers_raise_and_restore_original_handlers(self):
        previous = {signal.SIGTERM: object(), signal.SIGINT: object()}
        for signum in previous:
            with self.subTest(signal=signum), \
                    patch.object(worker.signal, "getsignal", side_effect=previous.__getitem__), \
                    patch.object(worker.signal, "signal") as install:
                with self.assertRaisesRegex(KeyboardInterrupt, signal.Signals(signum).name):
                    with worker.interrupt_on_termination():
                        worker.handle_termination(signum, None)
                self.assertEqual(install.call_args_list[0].args, (signal.SIGTERM, worker.handle_termination))
                self.assertEqual(install.call_args_list[1].args, (signal.SIGINT, worker.handle_termination))
                self.assertEqual(install.call_args_list[2].args, (signal.SIGTERM, previous[signal.SIGTERM]))
                self.assertEqual(install.call_args_list[3].args, (signal.SIGINT, previous[signal.SIGINT]))

    def test_interruption_keeps_first_closed_prediction_and_reports_progress(self):
        row = dict(pipeline.synthetic_inputs()[0], input_ids=[1, 2], prompt="artificial")
        work = [{"canonical_index": 0, "identity": row["identity"], "cell_key": key,
                 "rank": 8, "benchmark": row["benchmark"]} for key in ("native", "loop_k2")]
        first = {"raw_completion": "Answer: (A)", "generated_token_ids": [4, 151645],
                 "generated_token_count": 2, "extraction": {"extraction_status": "ok"}}
        torch = MagicMock()
        torch.cuda.max_memory_allocated.return_value = 1234
        torch.cuda.max_memory_reserved.return_value = 2345
        timing = MagicMock()
        timing.summary.return_value = {}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "worker"
            args = worker.parser().parse_args(["--inference-dir", "/inputs", "--model-dir", "/model",
                "--output-dir", str(root), "--rank", "8", "--world-size", "16", "--synthetic",
                "--gpu-family", "A100", "--packing", "2", "--slot", "1"])

            def generate(*unused):
                if generate.calls:
                    worker.handle_termination(signal.SIGTERM, None)
                generate.calls += 1
                return first

            generate.calls = 0
            with patch.object(pipeline, "load_inputs", return_value=[row]), \
                    patch.object(pipeline, "prepare_row", return_value=row), \
                    patch.object(worker, "select_work", return_value=work), \
                    patch.object(worker, "load_runtime", return_value=(torch, object(), object(),
                        {"gpu": "NVIDIA A100", "total_memory_bytes": 80 * 1024**3})), \
                    patch.object(worker, "acquire", side_effect=generate), \
                    patch.object(run_phase11_accuracy, "ForwardTiming", return_value=timing), \
                    patch.object(worker.signal, "signal"), \
                    patch.object(worker.signal, "getsignal", return_value=signal.SIG_DFL), \
                    patch("builtins.print"):
                with self.assertRaises(KeyboardInterrupt):
                    worker.run(args)
            saved = json.loads((root / "records/record-000001.jsonl").read_text())
            self.assertEqual(saved["raw_completion"], first["raw_completion"])
            self.assertEqual(saved["generated_token_ids"], first["generated_token_ids"])
            self.assertEqual(saved["rank"], 8)
            self.assertEqual(saved["world_size"], 16)
            self.assertFalse((root / "records/record-000002.jsonl").exists())
            progress = json.loads((root / "progress/progress-000001.json").read_text())
            self.assertEqual((progress["completed"], progress["assigned_count"], progress["generated_tokens"]), (1, 2, 2))
            self.assertEqual((progress["packing"], progress["slot"], progress["peak_allocated_bytes"]), (2, 1, 1234))
            self.assertEqual(progress["identity"], row["identity"])
            failure = json.loads((root / "failure.json").read_text())
            self.assertEqual((failure["exception_type"], failure["completed"]), ("KeyboardInterrupt", 1))
            self.assertEqual(json.loads((root / "env.json").read_text())["packing"], 2)
            # Compatibility stream closes and keeps the completed record plus explicit interruption.
            stream = [json.loads(line) for line in (root / "records.jsonl").read_text().splitlines()]
            self.assertEqual(len(stream), 2)
            self.assertEqual(stream[0], saved)
            timing.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
