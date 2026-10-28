"""CPU-only checks of material deployment, topology and preflight admission."""
import argparse
import importlib.util
from pathlib import Path
import sys
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/loopscope"
sys.path.insert(0, str(SCRIPTS))


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


launch = load("phase12_followup_launch")
start = load("phase12_followup_start")


class FollowupLaunchTests(unittest.TestCase):
    def test_direct_user_waiver_skips_preflight_without_claiming_pass(self):
        config = self.config()
        config.update(preflight_root=None, preflight_status="USER_WAIVED_LONG_PREFLIGHT",
                      preflight_waiver={"authority": "direct_user_instruction_20261028"})
        self.assertEqual(start.validate_config(config), ("formal", 8))
        self.assertEqual(start.admit_formal(config)["status"], "USER_WAIVED_LONG_PREFLIGHT")
        config["packing"] = 2
        with self.assertRaisesRegex(ValueError, "prepared resource plan"):
            start.admit_formal(config)

    def test_prepared_packing_plan_is_truthful_and_subset_path_is_forwarded(self):
        from tflt.loopscope.phase12_followup_packing import prepared_plan
        config = self.config()
        config.update(packing=2, preflight_root=None, preflight_status="USER_WAIVED_LONG_PREFLIGHT",
                      preflight_waiver={"authority": "direct_user_instruction_20261028"},
                      packing2_plan=prepared_plan())
        admission = start.admit_formal(config)
        self.assertEqual(admission["long_budget_memory_and_throughput"], "UNMEASURED")
        self.assertIs(admission["packing2_plan"]["submission_authorized"], False)
        config["packing2_plan"] = True
        with self.assertRaisesRegex(ValueError, "prepared resource plan"):
            start.admit_formal(config)

    def test_one_node_topology_and_extra_cards_rejected(self):
        self.assertEqual(launch.topology({}, 1), (0, 0))
        self.assertEqual(launch.topology({"WORLD_SIZE": "8", "RANK": "7", "LOCAL_RANK": "7",
                                         "LOCAL_WORLD_SIZE": "8"}, 8), (7, 7))
        for env, cards in [({"WORLD_SIZE": "16", "RANK": "0", "LOCAL_RANK": "0"}, 8),
                           ({"WORLD_SIZE": "8", "RANK": "7", "LOCAL_RANK": "3"}, 8), ({}, 16)]:
            with self.assertRaises(ValueError):
                launch.topology(env, cards)

    def test_device_mask_resolves_actual_distinct_96g_h20s(self):
        raw = "GPU-a, NVIDIA H20, 97871\nGPU-b, NVIDIA H20, 97871\n"
        self.assertEqual(launch.select_inventory(raw, "1", 1)[0]["uuid"], "GPU-b")
        self.assertEqual(launch.select_inventory(raw, "GPU-a", 1)[0]["uuid"], "GPU-a")
        with self.assertRaises(ValueError):
            launch.select_inventory(raw, "0,0", 2)
        with self.assertRaises(ValueError):
            launch.select_inventory(raw, None, 1)
        for bad in ("GPU-a, NVIDIA H20, 143000\n", "GPU-a, NVIDIA A100, 81920\n"):
            with self.assertRaises(ValueError):
                launch.select_inventory(bad, None, 1)

    def test_worker_command_carries_schedule_and_independent_slot(self):
        args = argparse.Namespace(inference_dir=Path("/inference"), model_dir=Path("/model"),
            total_gpus=8, packing=2, source_commit="revision", selection_file=Path("/selection.json"),
            preflight_specs=None)
        command = launch.worker_command(args, Path("/output"), 7, 1)
        for key, value in (("--world-size", "8"), ("--rank", "7"), ("--slot", "1"),
                           ("--packing", "2"), ("--selection-file", "/selection.json")):
            self.assertEqual(command[command.index(key) + 1], value)
        self.assertNotIn("--synthetic", command)

    def config(self):
        return {"phase": "formal", "total_cards": 8, "quota_project": "h20_agi_large_16",
                "packing": 1, "model": "Qwen/Qwen3-4B-Instruct-2507",
                "model_revision": "UNVERIFIED_OSS_COPY", "timeout_seconds": 604800,
                "preflight_root": "/run/preflight", "inference_files": {name:
                    "/approved/inference/" + ("supergpqa_5shot_cot.jsonl" if name == "supergpqa" else name + ".jsonl")
                    for name in start.BENCHMARKS}}

    def test_config_protects_new_whitelist_and_eight_card_boundary(self):
        config = self.config()
        self.assertEqual(start.validate_config(config), ("formal", 8))
        for key, value in (("total_cards", 16), ("quota_project", "h20_agi_large"),
                           ("model_revision", "VERIFIED"), ("preflight_root", None), ("packing", 3)):
            changed = dict(config, **{key: value})
            with self.assertRaises(ValueError):
                start.validate_config(changed)
        config["inference_files"]["supergpqa"] = "/approved/inference/supergpqa.jsonl"
        with self.assertRaises(ValueError):
            start.validate_config(config)
        config = self.config()
        config["inference_files"]["autologi"] = "/approved/scoring/autologi.jsonl"
        with self.assertRaises(ValueError):
            start.validate_config(config)

    def preflight(self):
        keys = ("native", "loop_k2", "current_t_k2_l05", "loop_k3", "fixed_t0_k3_l09")
        cases = [{"cell_key": key, "max_new_tokens": 64, "min_new_tokens": 64,
                  "generated_token_count": 64, "prompt_token_length": 5419,
                  "processor_order_verified": True} for key in keys]
        for key, limit in (("native", 32768), ("current_t_k2_l05", 38912), ("fixed_t0_k3_l09", 38912)):
            cases.append({"cell_key": key, "max_new_tokens": limit, "min_new_tokens": limit,
                          "generated_token_count": limit, "prompt_token_length": 5419,
                          "processor_order_verified": True})
        return {"status": "RAW_COMPLETE", "engineering_synthetic": True,
                "full_length_forced_verified": True, "long_budget_coverage": [32768, 38912],
                "oom_count": 0, "memory_headroom_fraction": .7, "preflight_cases": cases}

    def test_preflight_rejects_early_eos_and_missing_sampling_evidence(self):
        summary = self.preflight()
        start.validate_preflight(summary)
        summary["preflight_cases"][5]["generated_token_count"] = 64
        with self.assertRaises(ValueError):
            start.validate_preflight(summary)
        summary = self.preflight()
        summary["preflight_cases"][0]["processor_order_verified"] = False
        with self.assertRaises(ValueError):
            start.validate_preflight(summary)
        summary = self.preflight()
        summary["memory_headroom_fraction"] = .19
        with self.assertRaises(ValueError):
            start.validate_preflight(summary)


if __name__ == "__main__":
    unittest.main()
