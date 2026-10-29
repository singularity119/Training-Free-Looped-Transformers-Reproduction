"""CPU evidence for two-node A100 placement and missing-only repartitioning."""
import argparse
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from tflt.loopscope.phase12_followup_packing import prepared_plan, validate_plan, configure_allocator, ALLOCATOR_CONFIG
from tflt.loopscope.phase12_followup_acquisition import assigned_work

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts/loopscope'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('a100_launch_test', SCRIPTS / 'phase12_followup_launch.py')
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)

class Done:
    def poll(self): return 0

class A100RuntimeTests(unittest.TestCase):
    def test_a100_plan_caps_actual_80gb_device(self):
        plan = prepared_plan(gpu_family='A100', total_cards=16)
        self.assertIs(validate_plan(plan), plan)
        calls = []
        cuda = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
            get_device_properties=lambda _: types.SimpleNamespace(name='NVIDIA A100-SXM4-80GB',total_memory=85094825984),
            get_allocator_backend=lambda: 'native',set_per_process_memory_fraction=lambda f,d: calls.append((f,d)),
            get_per_process_memory_fraction=lambda _: .23)
        with patch.dict(os.environ, {'PYTORCH_CUDA_ALLOC_CONF': ALLOCATOR_CONFIG}):
            evidence = configure_allocator(types.SimpleNamespace(cuda=cuda),plan)
        self.assertEqual(calls,[(.23,0)])
        self.assertEqual(evidence['physical_cards'],16)
        self.assertEqual(evidence['gpu_family'],'A100')
        self.assertFalse(evidence['non_pytorch_cuda_memory_included_in_cap'])
        self.assertEqual(launch.topology({'WORLD_SIZE':'16','RANK':'15','LOCAL_RANK':'7','LOCAL_WORLD_SIZE':'8'},16),(15,7))
        with self.assertRaises(ValueError):
            launch.select_inventory('GPU-a, NVIDIA A100-SXM4-40GB, 40960',None,1,'A100')

    def test_node_leaders_launch_disjoint_global_rank_and_slot_sets(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            pp = root/'packing.json'; pp.write_text(json.dumps(prepared_plan(gpu_family='A100',total_cards=16)))
            args = argparse.Namespace(inference_dir=root/'inference',model_dir=root/'model',output_dir=root/'runs',
                total_gpus=16,packing=3,packing_plan=pp,preflight_specs=None,selection_file=root/'selection.json',
                source_commit='prepared',timeout_seconds=604800)
            commands=[]
            for node in range(2):
                devices=[{'uuid':f'GPU-node{node}-{i}','name':'NVIDIA A100-SXM4-80GB','memory_mib':81920} for i in range(8)]
                samples=[dict(uuid=d['uuid'],memory_used_mib=20000,memory_total_mib=81920,utilization_gpu_percent=100) for d in devices]
                env={'WORLD_SIZE':'16','LOCAL_WORLD_SIZE':'8','RANK':str(node*8),'LOCAL_RANK':'0'}
                def spawn(command, **kwargs):
                    commands.append((command,kwargs['env'])); return Done()
                with patch.dict(os.environ,env,clear=True),patch.object(launch,'node_devices',return_value=devices),\
                     patch.object(launch,'sample_devices',return_value=samples),patch.object(launch.subprocess,'Popen',side_effect=spawn):
                    launch.launch(args)
            actual={(int(c[c.index('--rank')+1]),int(c[c.index('--slot')+1])) for c,e in commands}
            self.assertEqual(actual,{(r,s) for r in range(16) for s in range(3)})
            self.assertEqual(len(commands),48)
            self.assertTrue(all(c[c.index('--world-size')+1]=='16' and 'WORLD_SIZE' not in e for c,e in commands))
            for node in range(2):
                evidence=json.loads((root/f'runs/node-{node:02d}/complete.json').read_text())
                self.assertEqual(evidence['physical_cards'],8)
                self.assertEqual(evidence['total_physical_cards'],16)

    def test_six_single_gpu_nodes_launch_eighteen_independent_slots(self):
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            pp = root/'packing.json'; pp.write_text(json.dumps(prepared_plan(gpu_family='A100',total_cards=6,packing=3)))
            args = argparse.Namespace(inference_dir=root/'inference',model_dir=root/'model',output_dir=root/'runs',
                total_gpus=6,gpus_per_node=1,gpu_family='A100',packing=3,packing_plan=pp,preflight_specs=None,
                selection_file=root/'selection.json',source_commit='prepared',timeout_seconds=604800)
            commands=[]
            for node in range(6):
                devices=[{'uuid':f'GPU-node{node}','name':'NVIDIA A100-SXM4-80GB','memory_mib':81920}]
                samples=[dict(uuid=d['uuid'],memory_used_mib=20000,memory_total_mib=81920,utilization_gpu_percent=100) for d in devices]
                env={'WORLD_SIZE':'6','LOCAL_WORLD_SIZE':'1','RANK':str(node),'LOCAL_RANK':'0'}
                def spawn(command, **kwargs):
                    commands.append((command,kwargs['env'])); return Done()
                with patch.dict(os.environ,env,clear=True),patch.object(launch,'node_devices',return_value=devices),\
                     patch.object(launch,'sample_devices',return_value=samples),patch.object(launch.subprocess,'Popen',side_effect=spawn):
                    launch.launch(args)
            actual={(int(c[c.index('--rank')+1]),int(c[c.index('--slot')+1])) for c,e in commands}
            self.assertEqual(actual,{(r,s) for r in range(6) for s in range(3)})
            self.assertEqual(len(commands),18)
            self.assertEqual(len(list((root/'runs').glob('node-*/complete.json'))),6)
            with self.assertRaises(ValueError):
                launch.topology({'WORLD_SIZE':'6','LOCAL_WORLD_SIZE':'6','RANK':'0','LOCAL_RANK':'0'},6,1)

    def test_missing_only_is_exact_partition_with_unchanged_seed(self):
        planned=[{'identity':f'x/{i}','cell_key':'native','cell_id':'native','rollout_id':f'x/{i}/rollout-000','seed':20261026+64*i} for i in range(91)]
        missing=[x for i,x in enumerate(planned) if i % 3]
        for world in (6,16):
            work=[x for r in range(world) for s in range(3) for x in assigned_work(planned,world,r,3,s,missing)]
            self.assertEqual(sorted(work,key=lambda x:x['identity']),sorted(missing,key=lambda x:x['identity']))
            self.assertEqual(len(work),len(missing))

if __name__=='__main__': unittest.main()
