"""Run the fixed Qwen3 full-panel configuration and preserve failure evidence."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time




HERE = Path(__file__).resolve().parent


def publish(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def finish(children):
    for child in children:
        if child.poll() is None:
            child.terminate()
    for child in children:
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def run_group(root, evidence, scratch, devices, workers, batch, mode, expected):
    label = f'{mode}-w{workers}-b{batch}'
    attempt = scratch / label
    attempt.mkdir()
    logs = evidence / label
    logs.mkdir()
    children = []
    started = False
    count = len(devices) * workers
    result = dict(workers_per_gpu=workers, batch_size=batch, devices=devices)
    try:
        for slot in range(count):
            command = [sys.executable, str(HERE/'tune_worker.py'), '--root', str(root),
                       '--mode', mode, '--slot', str(slot), '--workers', str(workers),
                       '--batch', str(batch), '--attempt', str(attempt), '--evidence', str(logs)]
            with (logs/f'worker-{slot:02d}.log').open('w') as log:
                children.append(subprocess.Popen(command, env=dict(os.environ,
                    CUDA_VISIBLE_DEVICES=devices[slot % len(devices)]), stdout=log, stderr=subprocess.STDOUT))
        while True:
            exits = [p.poll() for p in children]
            failed = [code for code in exits if code not in (None,0)]
            if failed:
                if all(code==42 for code in failed):
                    return dict(result,status='oom')
                if mode!='full' and all(code in (42,43) for code in failed):
                    return dict(result,status='mismatch')
                raise RuntimeError(f'{label}: worker exit codes {exits}, see {logs}')
            if mode!='full' and not started and all((attempt/f'ready-{i}').exists() for i in range(count)):
                (attempt/'go').touch()
                started = True
            if all(code==0 for code in exits):
                break
            time.sleep(.25 if not started and mode!='full' else 1)
        if mode=='full':
            return dict(result,status='ok')
        if not started:
            raise ValueError(f'{label}: missing synchronized start')
        samples = [json.loads((attempt/f'sample-{slot}.json').read_bytes()) for slot in range(count)]
        if any(not (math.isfinite(s['start']) and math.isfinite(s['end']) and s['end']>s['start'])
               or type(s['questions']) is not int or s['questions']<0
               or type(s['tokens']) is not int or s['tokens']<0 for s in samples):
            raise ValueError(f'{label}: invalid timing or counts')
        seconds = max(s['end'] for s in samples)-min(s['start'] for s in samples)
        measured = sum(s['questions'] for s in samples)
        return dict(result,status='ok',gpu_count=len(devices),wall_seconds=seconds,
                    completed_pairs=measured,generated_tokens=sum(s['tokens'] for s in samples),
                    correctness_passed=(measured==expected), worker_samples=samples)
    finally:
        finish(children)


def visible_devices():
    mask = os.environ.get('CUDA_VISIBLE_DEVICES')
    if mask is None:
        output = subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True)
        return [s.strip() for s in output.splitlines() if s.strip()]
    return [s.strip() for s in mask.split(',') if s.strip()]


def main(root, evidence):
    cfg = json.loads((root / "config.json").read_bytes())
    devices = visible_devices()
    if len(devices) != 8 or len(set(devices)) != 8:
        raise RuntimeError("expected eight distinct L20Z devices")
    w = cfg["packing"]
    b = cfg["batch_size"]
    publish(evidence / "selected.json", dict(mode="fixed_full", workers_per_gpu=w,
                                            batch_size=b, cards=len(devices)))
    with tempfile.TemporaryDirectory(prefix="q3-loop-full-") as tmp:
        scratch = Path(tmp)
        os.environ["MODEL_LOAD_SLOTS"] = tmp
        result = run_group(root, evidence, scratch, devices, w, b, "full", None)
        publish(evidence / "full-result.json", result)
        if result["status"] != "ok":
            raise RuntimeError(f"fixed full generation ended: {result['status']}")


if __name__ == "__main__":
    main(*(Path(value).resolve() for value in sys.argv[1:]))
