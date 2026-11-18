import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

PATH=Path(__file__).resolve().parents[1]/"scripts/loopscope/gemma4_extension/acquisition.py"
SPEC=importlib.util.spec_from_file_location("gemma_acquisition",PATH)
MODULE=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
BINDING={"model_name":"gemma-4-E4B-it","eos_token_id":[1,106,50]}
ROW={"identity":"sample","benchmark":"gpqa_main","stratum":"gpqa_main","choice_labels":["A","B","C","D"]}


def record():
    probe=dict(entropy=[1.]*43,kl_to_final=[0.]*43,projection_max_abs=0.,prediction_position=1)
    return dict(schema_version=1,model="e4b",model_name="gemma-4-E4B-it",**{k:ROW[k] for k in ("identity","benchmark","stratum")},
        input_ids=[2,107],generated_ids=[10,11,1],generated_text="Final answer: A",
        terminal_token_id=1,truncated=False,stop_reason="eos",target_gold_loaded=False,
        answer_anchor=dict(status="ok",token_index=1,value="A",character_start=14,merged_marker=False),
        p0=probe,panswer=dict(probe,prediction_position=2),resources={},provenance={})


class GemmaAcquisitionTests(unittest.TestCase):
    def test_valid_and_raw_prediction_position(self):
        MODULE.validate_record(record(),ROW,BINDING)
        changed=record()
        changed["panswer"]["prediction_position"]=3
        with self.assertRaisesRegex(ValueError,"position"):
            MODULE.validate_record(changed,ROW,BINDING)

    def test_43_boundaries_and_finite(self):
        for values in ([0.]*33,[float("nan")]*43):
            changed=record()
            changed["p0"]["entropy"]=values
            with self.assertRaisesRegex(ValueError,"43 finite"):
                MODULE.validate_record(changed,ROW,BINDING)

    def test_truncated_missing_and_frozen_eos(self):
        changed=record()
        changed.update(generated_ids=[10]*8192,terminal_token_id=None,truncated=True,stop_reason="max_new_tokens",panswer=None)
        changed["answer_anchor"].update(status="truncated",token_index=None,value=None)
        MODULE.validate_record(changed,ROW,BINDING)
        changed["generated_ids"].pop()
        with self.assertRaisesRegex(ValueError,"budget"):
            MODULE.validate_record(changed,ROW,BINDING)
        for eos in [1,106,50]:
            changed=record()
            changed["generated_ids"][-1]=eos
            changed["terminal_token_id"]=eos
            MODULE.validate_record(changed,ROW,BINDING)

    def test_prior_invalid_preserved_valid_not_recomputed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"records").mkdir()
            (root/"records/000001.json").write_text(json.dumps(record()))
            (root/"records/000002.json").write_text('{"identity":"unknown"}')
            valid,invalid=MODULE.prior_records([root],[ROW],BINDING)
            self.assertEqual(list(valid),["sample"])
            self.assertEqual(len(invalid),1)

    def test_frozen_task_grammars(self):
        self.assertEqual(MODULE.answer_arguments(ROW)["allowed_letters"],"ABCD")
        self.assertEqual(MODULE.answer_arguments({"answer_spec":{"kind":"literal","values":["True","False"]}}),{"answer_kind":"boolean"})
        self.assertEqual(MODULE.answer_arguments({"answer_spec":{"kind":"native_choice","options":[{"label":"A"},{"label":"B"}]}})["allowed_letters"],"AB")


if __name__=="__main__":
    unittest.main()
