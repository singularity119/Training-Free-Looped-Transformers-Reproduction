"""CPU coverage for two-node recovery admission; no launch or network calls."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tflt.loopscope.phase12_followup_packing import prepared_plan

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/loopscope/phase12_followup_start.py'
spec = importlib.util.spec_from_file_location('followup_start_a100', SCRIPT)
start = importlib.util.module_from_spec(spec)
spec.loader.exec_module(start)


class A100BootstrapTests(unittest.TestCase):
    def config(self):
        return {'phase': 'formal', 'total_cards': 16, 'packing': 3,
                'gpu_family': 'A100', 'quota_project': 'a100_agi_large_16',
                'model': 'Qwen/Qwen3-4B-Instruct-2507', 'model_revision': 'UNVERIFIED_OSS_COPY',
                'timeout_seconds': 604800, 'preflight_root': None,
                'preflight_status': 'USER_WAIVED_LONG_PREFLIGHT',
                'preflight_waiver': {'authority': 'direct_user_instruction_20261028'},
                'packing2_plan': prepared_plan(gpu_family='A100', total_cards=16),
                'inference_files': {b: '/approved/inference/' +
                    ('supergpqa_5shot_cot.jsonl' if b == 'supergpqa' else b + '.jsonl')
                    for b in start.BENCHMARKS}}

    def test_only_explicit_a100_profile_accepts_sixteen_cards(self):
        c = self.config()
        self.assertEqual(start.validate_config(c), ('formal', 16))
        self.assertEqual(start.admit_formal(c)['status'], 'USER_WAIVED_LONG_PREFLIGHT')
        for replacement in ({'gpu_family': 'H20'}, {'quota_project': 'h20_agi_large_16'}, {'total_cards': 8}):
            with self.assertRaises(ValueError):
                start.validate_config(dict(c, **replacement))
        with self.assertRaises(ValueError):
            start.admit_formal(dict(c, packing2_plan=prepared_plan()))

    def test_three_slots_admit_only_explicit_a100_policy(self):
        c = self.config()
        c.update(packing=3, packing2_plan=prepared_plan(gpu_family="A100", total_cards=16, packing=3))
        self.assertEqual(start.validate_config(c), ("formal", 16))
        self.assertEqual(start.admit_formal(c)["packing2_plan"]["per_process_memory_fraction"], .23)
        self.assertEqual(start.admit_formal(c)["packing2_plan"]["total_allocator_fraction"], .69)
        with self.assertRaises(ValueError):
            start.admit_formal(dict(c, packing2_plan=prepared_plan()))

    def test_six_single_gpu_nodes_use_default_pool(self):
        c = self.config()
        c.update(total_cards=6, quota_project=None, gpus_per_node=1,
                 packing2_plan=prepared_plan(gpu_family="A100", total_cards=6))
        self.assertEqual(start.validate_config(c), ("formal", 6))
        self.assertEqual(start.admit_formal(c)["packing2_plan"]["total_cards"], 6)
        for rank in range(6):
            env = {"WORLD_SIZE": "6", "RANK": str(rank), "LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "1"}
            self.assertEqual(start.allocation_topology(env, 6, 1), (rank, 0, rank, 6))
        with self.assertRaises(ValueError):
            start.validate_config(dict(c, quota_project="a100_agi_large_16"))

    def test_two_platform_leaders_and_local_rank_mapping(self):
        for rank in range(16):
            env = {'WORLD_SIZE': '16', 'RANK': str(rank), 'LOCAL_RANK': str(rank % 8), 'LOCAL_WORLD_SIZE': '8'}
            self.assertEqual(start.allocation_topology(env, 16), (rank, rank % 8, rank // 8, 2))
        with self.assertRaises(ValueError):
            start.allocation_topology({'WORLD_SIZE': '16', 'RANK': '8', 'LOCAL_RANK': '8'}, 16)

    def test_peer_wait_aborts_on_failure_instead_of_sealing_early(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'runs/node-01').mkdir(parents=True)
            (root / 'runs/node-01/failure.json').write_text(json.dumps({'reason': 'worker failure'}))
            with self.assertRaisesRegex(ValueError, 'peer failed'):
                start.wait_file(root / 'runs/node-01/complete.json', root, 1e20)
            (root / 'runs/node-01/failure.json').unlink()
            with mock.patch.object(start.time, 'monotonic', return_value=2):
                with self.assertRaises(TimeoutError):
                    start.wait_file(root / 'recovery_ready.json', root, 1)
            (root / 'recovery_ready.json').write_text('{}')
            start.wait_file(root / 'recovery_ready.json', root, 1)


if __name__ == '__main__':
    unittest.main()
