#!/usr/bin/env python3
"""Build and optionally upload three independently named, immutable GPQA jobs."""
import argparse
import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from tflt.loopscope.phase14_gpqa import load_pool, PROMPT, write_json

FILES = ['src/tflt/__init__.py', 'src/tflt/config.py',
    'src/tflt/loopscope/__init__.py', 'src/tflt/loopscope/schema.py',
    'src/tflt/loopscope/phase2_schema.py', 'src/tflt/loopscope/phase14_model.py',
    'src/tflt/loopscope/phase14_gpqa.py',
    'scripts/loopscope/phase14_gpqa_worker.py', 'scripts/loopscope/phase14_gpqa_start.py',
    'scripts/loopscope/phase14_gpqa_score.py']
IMAGE = 'reg.docker.alibaba-inc.com/algorithm/quake:torch-2.10-cuda128-cudnn9-rocky9-train-v2.0'
OSS = 'oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase14/gpqa/'
MOUNT = '/jindofs_temp/users/557030/tflt/phase14/gpqa/'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', required=True)
    p.add_argument('--upload', action='store_true')
    p.add_argument('--group', choices=['CE', 'SP', 'FROB'])
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--task-description')
    p.add_argument('--score-completed-panel', action='store_true')
    args = p.parse_args()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=REPO, text=True).strip()
    top = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], cwd=REPO, text=True).strip()
    if branch != 'loopscope' or top != str(REPO):
        raise ValueError('checkout mismatch')
    subprocess.run(['git', 'merge-base', '--is-ancestor', '4f59bd93eca4da3cbf458a93508f91c5b23912bc', 'HEAD'], cwd=REPO, check=True)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    dirty = subprocess.check_output(['git', 'status', '--short', '--branch'], cwd=REPO, text=True)
    root = REPO / '.planning/phase14/gate_d' / args.run_id
    root.mkdir(parents=True, exist_ok=False)
    pool = REPO.parent / '资产/数据/phase13/gate_c/restored_20261102/instruct-pool.json'
    rows = load_pool(pool)
    stamp = datetime.datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d%H%M%S')
    upload = []
    for group, train in [('CE','c8_epoch_ce_adam8'), ('SP','c8_epoch_sp_adam8'), ('FROB','c9_epoch_frob_adam8')]:
        if args.group and group != args.group:
            continue
        arm = group.lower()
        run = args.run_id + '/' + arm
        bundle = root / arm
        package = bundle / 'package'
        package.mkdir(parents=True)
        for relative in FILES:
            dest = package / 'code' / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / relative, dest)
        shutil.copyfile(REPO / 'scripts/loopscope/phase14_gpqa_bootstrap.py', package / 'bootstrap.py')
        checkpoint = '/jindofs_temp/users/557030/tflt/phase14/train/gate_c/' + train + '/formal_full_' + arm + '_epoch1/checkpoint'
        config = dict(group=group, gpu_type='A100-8x-640G', train_node_num=8,
            quota_project='a100_agi_large_32', packing_cap=4, max_new_tokens=8192,
            model_dir='/jindofs_temp/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507',
            checkpoint_dir=checkpoint, gpqa_pool=MOUNT+args.run_id+'/instruct-pool.json',
            output_dir=MOUNT+run+'/output', attempt_id='formal1', source_commit=head,
            code_root=MOUNT+run+'/code', bootstrap_evidence_dir=MOUNT+run+'/bootstrap',
            runtime_dir='/tmp/phase14-gpqa-'+arm+'-'+stamp, base_python='bootstrap_interpreter',
            wall_seconds=604800, preflight_wall_seconds=1700, preflight_only=args.preflight_only)
        if args.score_completed_panel:
            if group != 'SP' or args.preflight_only:
                raise ValueError('only recovered SP may close this panel')
            config['score_panel'] = {
                'ce_root': MOUNT+'d1_20261108/ce/output',
                'sp_root': config['output_dir'],
                'frob_root': MOUNT+'d1_20261108/frob/output',
                'gold': '/jindofs_temp/users/557030/tflt/phase11/d11/20261021T185735Z/inputs/formal/sealed/gpqa_main-gold.jsonl',
                'output': MOUNT+run+'/scoring'}
        write_json(package / 'runtime_config.json', config)
        description = ('评测LoopScope第14阶段FULL '+group+'最终487步checkpoint，在GPQA Main448上以Phase14分轮KV、BF16 greedy生成；同任务先模型缓存及显存预检，再全量448条并封存严格末行答案提取，不读取gold。')
        if args.preflight_only:
            description = '诊断Phase14 '+group+'最终487步模型的缓存一致性预检失败；仅合成输入逐步汇总数值误差，保留原容差，不生成GPQA答案、不评分。'
        if args.task_description:
            description = args.task_description
        job_alias = {'CE':'ce','SP':'sp','FROB':'fr'}[group]
        submission = dict(emp_id='557030', demand_id='10923',
            job_name='expr_gq_'+job_alias+'_v1_r_'+stamp, model_task_desc=description,
            code_url='git@gitlab.alibaba-inc.com:Yufeng_Intern/Big_Model_Intern.git hxt',
            training_image_path=IMAGE, entry_file=MOUNT+run+'/bootstrap.py',
            training_start_params=' --config '+MOUNT+run+'/runtime_config.json --execute',
            gpu_type='A100-8x-640G', train_node_num=8, train_node_shared_mem=16,
            train_node_disk_size=128, quota_project='a100_agi_large_32', framework='pytorch',
            region='zhangbei', training_inputs='["/jindofs_temp:jindo:jindo-lake3:/other_sample"]',
            benchmark='odps://sec_large_dev/tables/xinghe_llm_benchmark/ds=20231225')
        write_json(bundle/'submission.json', submission)
        write_json(bundle/'manifest.json', dict(group=group, checkpoint=checkpoint,
            expected_records=448, source_files=FILES, source_commit=head,
            task_description=description, oss_root=OSS+run, template=PROMPT,
            parser='STRICT_LAST_NONEMPTY_LINE_FINAL_ANSWER', model_revision='UNVERIFIED_OSS_COPY',
            training_runtime='torch2.6.0/CUDA12.8/transformers4.57.1',
            inference_runtime='official image torch2.10/CUDA12.8; actual versions recorded at startup',
            live_image_document_access='IAB_TIMEOUT_AND_WEB_INACCESSIBLE',
            image_evidence='Phase14 Gate A a5 successful official image; actual pull/start/load pending',
            live_quota_check='USER_SELECTED_QUOTA; SERVER_ADMISSION_PENDING'))
        for file in sorted(package.rglob('*')):
            if file.is_file():
                upload.append((file, OSS+run+'/'+str(file.relative_to(package))))
    write_json(root/'provenance.json', dict(branch=branch, head=head, dirty=dirty,
        run_id=args.run_id, groups=[args.group] if args.group else ['CE','SP','FROB'], expected=448 if args.group else 1344,
        source_pool=str(pool), pool_rows=len(rows), gold_read=False,
        executor='01a1b6d8-48ac-7261-b455-1f4170cbb7b4'))
    upload.append((pool, OSS+args.run_id+'/instruct-pool.json'))
    if args.upload:
        flags = ['-e','oss-cn-zhangjiakou.aliyuncs.com','--retry-times','0','--connect-timeout','5','--read-timeout','60']
        for file, destination in upload:
            result = subprocess.run(['/Users/singularity/.local/bin/ossutil','cp',str(file),destination,*flags], capture_output=True, timeout=90)
            if result.returncode:
                raise RuntimeError('upload failed: '+str(file.name))
            back = subprocess.run(['/Users/singularity/.local/bin/ossutil','cat',destination,'--quiet',*flags], capture_output=True, timeout=90)
            if back.returncode or back.stdout != file.read_bytes():
                raise RuntimeError('direct readback differs: '+str(file.name))
        write_json(root/'upload.json',dict(files=len(upload),direct_readback_equal=True,pool_rows=448))
    print(json.dumps(dict(root=str(root),uploaded=args.upload,files=len(upload),pool_rows=len(rows))))


if __name__ == '__main__':
    main()
