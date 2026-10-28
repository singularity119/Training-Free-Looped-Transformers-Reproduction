"""The preparation command cannot publish or submit while the source is active."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / "scripts/loopscope/phase12_followup_submit_prepared.py"
SPEC = importlib.util.spec_from_file_location("prepared_submit_test", PATH)
submit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(submit)


class PreparedSubmitTests(unittest.TestCase):
    def response(self, status):
        return io.BytesIO(json.dumps({"success": True, "data": {
            "modelTrainingJobId": 4421649, "jobStatus": status}}).encode())

    def test_active_source_blocks_before_any_publication_or_submission(self):
        with patch.object(submit.urllib.request, "urlopen", return_value=self.response("RUNNING")), \
                patch.object(submit.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "still active"):
                submit.prior_states([4421649])
            run.assert_not_called()

    def test_terminal_source_is_recorded_but_does_not_submit_itself(self):
        with patch.object(submit.urllib.request, "urlopen", return_value=self.response("STOPPED")):
            self.assertEqual(submit.prior_states([4421649]), [{"job_id": 4421649, "status": "STOPPED"}])

    def test_default_preview_has_no_network_or_process_side_effect(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as output:
            root = Path(folder)
            (root / "experiment.json").write_text(json.dumps({"packing": 2, "planned_records": 17035,
                                                             "prior_job_ids": [4421649]}))
            (root / "submission.json").write_text(json.dumps({"gpu_type": "H20-8x", "train_node_num": 8,
                                                            "quota_project": "h20_agi_large_16"}))
            with patch("sys.argv", [str(PATH), "--bundle", str(root)]), \
                    patch.object(submit.urllib.request, "urlopen") as network, \
                    patch.object(submit.subprocess, "Popen") as process:
                submit.main()
            network.assert_not_called()
            process.assert_not_called()
            self.assertEqual(json.loads(output.getvalue())["status"], "PREPARED_ONLY_NOT_SUBMITTED")


if __name__ == "__main__":
    unittest.main()
