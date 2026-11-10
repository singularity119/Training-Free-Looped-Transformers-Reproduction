#!/usr/bin/env python3
"""Single CPU attempt, six-hour deadline, fresh persistent outputs, safe logs."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
import urllib.error

NETWORK_LOG = None


def network_event(value):
    if NETWORK_LOG is not None:
        with NETWORK_LOG.open("a") as stream:
            stream.write(json.dumps(value) + "\n")


def network_error(exc):
    result = {"error_type": type(exc).__name__}
    if isinstance(exc, urllib.error.HTTPError):
        result["http_status"] = exc.code
    if isinstance(exc, urllib.error.URLError):
        result.update(reason_type=type(exc.reason).__name__, reason_errno=getattr(exc.reason, "errno", None))
        if getattr(exc.reason, "verify_message", None):
            result["certificate_error"] = exc.reason.verify_message
    return result


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def resources(config):
    """Read the effective ancestor limits, not host-visible logical CPU count."""
    cpu, memory, evidence = [], [], []
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, relative = line.split(":", 2)
        names = controllers.split(",")
        candidates = []
        if not controllers:
            candidates.append((Path("/sys/fs/cgroup") / relative.lstrip("/"), "v2"))
        for kind in ("cpu", "memory"):
            if kind in names:
                for mount in Path("/sys/fs/cgroup").iterdir():
                    if kind in mount.name.split(","):
                        candidates.append((mount / relative.lstrip("/"), kind))
        for current, kind in candidates:
            while str(current).startswith("/sys/fs/cgroup"):
                if kind == "v2":
                    if (current / "cpu.max").exists():
                        quota, period = (current / "cpu.max").read_text().split()
                        if quota != "max":
                            cpu.append(int(quota) / int(period))
                            evidence.append({"file": str(current / "cpu.max"), "quota": int(quota), "period": int(period)})
                    if (current / "memory.max").exists():
                        value = (current / "memory.max").read_text().strip()
                        if value != "max":
                            memory.append(int(value))
                elif kind == "cpu" and (current / "cpu.cfs_quota_us").exists():
                    quota = int((current / "cpu.cfs_quota_us").read_text())
                    period = int((current / "cpu.cfs_period_us").read_text())
                    if quota > 0:
                        cpu.append(quota / period)
                        evidence.append({"file": str(current / "cpu.cfs_quota_us"), "quota": quota, "period": period})
                elif kind == "memory" and (current / "memory.limit_in_bytes").exists():
                    memory.append(int((current / "memory.limit_in_bytes").read_text()))
                if current == Path("/sys/fs/cgroup"):
                    break
                current = current.parent
    devices = len(list(Path("/dev").glob("nvidia[0-9]*")))
    result = {"effective_cpu_limit": min(cpu) if cpu else None,
              "effective_memory_bytes": min(memory) if memory else None,
              "gpu_devices": devices, "visible_logical_cpu_count": os.cpu_count(),
              "cpu_limit_evidence": evidence, "platform": platform.platform(),
              "python": sys.version, "hostname": platform.node()}
    cpu_cap = config.get("cpu_limit", 16)
    memory_cap = config.get("memory_limit_gib", 64) * 1024**3
    workers = max(config.get("workers", 1), config.get("verify_workers", 1))
    if (not cpu or not memory or not (workers <= min(cpu) <= cpu_cap)
            or not (0 < min(memory) <= memory_cap) or devices):
        raise ValueError("CPU_RESOURCE_ENVELOPE_NOT_VERIFIED")
    return result


def download(url, target, *, idle_timeout=120, total_timeout=1800, poll_seconds=2):
    """Bounded curl transfer with safe progress, then bounded Jindo publication.

    Download to node-local scratch so network progress is independent of FUSE.
    No response bodies, signed redirect URLs or source text enter logs.
    """
    if shutil.which("curl") is None:
        raise RuntimeError("CURL_REQUIRED")
    progress_path = NETWORK_LOG.parent / "download_progress.json"

    def progress(value):
        value["observed_unix"] = time.time()
        temporary = progress_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value))
        temporary.replace(progress_path)

    with tempfile.TemporaryDirectory(prefix="phase14-download-") as scratch:
        local = Path(scratch) / "payload"
        for index, endpoint in enumerate(("https://huggingface.co", "https://hf-mirror.com")):
            started = time.monotonic()
            address = url.replace("https://huggingface.co", endpoint, 1)
            # Config arrives over stdin; redirects/credentials are never printed.
            command = ["curl", "--config", "-", "--fail", "--location", "--silent",
                       "--connect-timeout", "30", "--max-time", str(total_timeout),
                       "--speed-limit", "65536", "--speed-time", str(idle_timeout),
                       "--output", str(local)]
            network_event({"file": target.name, "endpoint": endpoint, "status": "started"})
            child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, start_new_session=True)
            child.stdin.write(('url = "' + address + '"\n').encode())
            child.stdin.close()
            previous, last_growth, last_report = 0, started, 0
            reason = None
            try:
                while True:
                    now = time.monotonic()
                    size = local.stat().st_size if local.exists() else 0
                    if size > previous:
                        last_growth = now
                    if now - last_report >= 30 or child.poll() is not None:
                        progress({"file": target.name, "endpoint": endpoint, "phase": "download",
                                  "bytes": size, "elapsed_seconds": round(now - started, 1),
                                  "average_bytes_per_second": round(size / max(now - started, 0.001)),
                                  "idle_seconds": round(now - last_growth, 1),
                                  "no_growth_timeout_seconds": idle_timeout, "total_timeout_seconds": total_timeout})
                        last_report = now
                    previous = size
                    if child.poll() is not None:
                        break
                    if now - last_growth >= idle_timeout or now - started >= total_timeout:
                        reason = "no_byte_growth" if now - last_growth >= idle_timeout else "total_deadline"
                        break
                    time.sleep(poll_seconds)
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            if reason or child.returncode != 0:
                network_event({"file": target.name, "endpoint": endpoint, "status": "transport_failed",
                               "curl_exit_code": child.returncode, "reason": reason, "bytes": previous})
                local.unlink(missing_ok=True)
                if index == 1:
                    raise RuntimeError("DOWNLOAD_FAILED_OR_STALLED")
                continue
            if previous == 0:
                raise ValueError("EMPTY_DOWNLOAD")
            network_event({"file": target.name, "endpoint": endpoint,
                           "status": "network_complete", "bytes": previous})
            progress({"file": target.name, "phase": "publish", "bytes": previous,
                      "publish_timeout_seconds": 300})
            # A separate process makes the FUSE write/close/rename deadline enforceable.
            temporary = target.with_suffix(target.suffix + ".partial" + str(index))
            publish = subprocess.Popen([sys.executable, "-c",
                "import shutil,sys;from pathlib import Path;shutil.copyfile(sys.argv[1],sys.argv[2]);Path(sys.argv[2]).rename(sys.argv[3])",
                str(local), str(temporary), str(target)], stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=True)
            try:
                code = publish.wait(timeout=300)
            except subprocess.TimeoutExpired:
                os.killpg(publish.pid, signal.SIGKILL)
                publish.wait()
                raise TimeoutError("JINDO_PUBLICATION_TIMEOUT")
            if code:
                raise RuntimeError("JINDO_PUBLICATION_FAILED")
            progress({"file": target.name, "phase": "complete", "bytes": previous})
            network_event({"file": target.name, "endpoint": endpoint, "status": "complete", "bytes": previous})
            return previous


def dataset_metadata(config):
    for index, endpoint in enumerate(("https://huggingface.co", "https://hf-mirror.com")):
        try:
            url = endpoint + "/api/datasets/" + config["source_repo"] + "/revision/" + config["source_revision"]
            with urllib.request.urlopen(url, timeout=60) as response:
                result = json.load(response)
            network_event({"file": "dataset_metadata", "endpoint": endpoint, "status": "complete"})
            return result, endpoint
        except (urllib.error.URLError, TimeoutError) as exc:
            network_event({"file": "dataset_metadata", "endpoint": endpoint, "status": "transport_failed", **network_error(exc)})
            if index == 1:
                raise


def main():
    global NETWORK_LOG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = Path(args.config)
    config = json.loads(config_path.read_text())
    package = config_path.parent
    evidence = package / "bootstrap"
    evidence.mkdir(exist_ok=False)
    NETWORK_LOG = evidence / "network_events.jsonl"
    started = time.monotonic()
    deadline = started + 21600
    commands = []
    output = Path(config["output_root"])
    # An outer alarm also bounds downloads and setup, not only child processes.
    def expired(signum, frame):
        raise TimeoutError("ATTEMPT_WALL_LIMIT")
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(21600)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_PROGRESS_BARS="1",
               HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_TELEMETRY="1")

    def run(command, name, log=True):
        with (evidence / (name + ".log")).open("x") as stream:
            child = subprocess.Popen(command, env=env, start_new_session=True,
                                     stdout=stream if log else subprocess.DEVNULL, stderr=stream if log else subprocess.DEVNULL)
            try:
                code = child.wait(timeout=max(1, deadline - time.monotonic()))
            except BaseException:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                raise
        commands.append({"argv": command, "exit_code": code, "name": name})
        write(evidence / (name + "_command.json"), commands[-1])
        if code:
            raise ValueError("CHILD_" + name.upper() + "_FAILED")

    try:
        actual = resources(config)
        write(evidence / "resources.json", actual)
        probe = json.loads((package / "mount_probe.json").read_text())
        if probe["run_id"] != config["run_id"] or probe["oss_root"] != config["code_oss_root"]:
            raise ValueError("MOUNT_READBACK_MISMATCH")
        write(evidence / "mount_receipt.json", {"run_id": config["run_id"], "oss_input": probe["oss_root"],
            "mounted_package": str(package), "read_probe": True, "write_receipt": True})
        output.mkdir(parents=True, exist_ok=False)
        (output / "raw").mkdir()
        Path(config["tokenizer_root"]).mkdir()
        write(output / "config.json", config)
        write(evidence / "startup.json", {"run_id": config["run_id"], "zero_gpu_verified": True,
            "wall_seconds": 21600, "output_root": str(output), "source_revision": config["source_revision"],
            "tokenizer_revision": config["tokenizer_revision"], "allocated_cpu": actual["effective_cpu_limit"],
            "allocated_memory_bytes": actual["effective_memory_bytes"], "started_unix": time.time()})
        runtime = Path(tempfile.mkdtemp(prefix="phase14-cpu-")) / "venv"
        run([sys.executable, "-m", "venv", str(runtime)], "venv", log=False)
        python = str(runtime / "bin/python")
        run([python, "-m", "pip", "install", "--disable-pip-version-check", "numpy==2.0.2",
             "pyarrow==19.0.1", "transformers==4.57.1", "tokenizers==0.22.1", "jinja2==3.1.6"], "dependencies", log=False)
        # Stage only the authorized small code package on node-local disk.
        code = runtime.parent / "code"
        shutil.copytree(package / "code", code)
        if config.get("stage_small_hf_metadata", False):
            for filename in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "config.json"):
                shutil.copyfile(package / "tokenizer" / filename, Path(config["tokenizer_root"]) / filename)
            metadata = json.loads((package / "source_metadata.json").read_text())
            metadata_endpoint = metadata["source_endpoint"]
            write(evidence / "staged_metadata_readback.json", {"tokenizer_files": 5,
                "repo": config["tokenizer_repo"], "revision": config["tokenizer_revision"],
                "metadata_endpoint": metadata_endpoint, "dataset_bytes_staged_on_host": 0})
        else:
            for filename in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "config.json"):
                download("https://huggingface.co/" + config["tokenizer_repo"] + "/resolve/" +
                         config["tokenizer_revision"] + "/" + filename, Path(config["tokenizer_root"]) / filename)
            metadata, metadata_endpoint = dataset_metadata(config)
        if metadata["sha"] != config["source_revision"]:
            raise ValueError("REMOTE_DATASET_REVISION_MISMATCH")
        manifest = {"repo": config["source_repo"], "revision": config["source_revision"],
            "source_file": config["source_file"], "source_path": config["source_path"],
            "metadata_endpoint": metadata_endpoint,
            "download_endpoint_evidence": str(NETWORK_LOG),
            "license": metadata.get("cardData", {}).get("license"),
            "license_name": metadata.get("cardData", {}).get("license_name"),
            "source_semantics": "Original answer/reference_answer retained; reasoning may be synthetic; not human-validated truth",
            "tokenizer_repo": config["tokenizer_repo"], "tokenizer_revision": config["tokenizer_revision"]}
        write(output / "source_manifest.json", manifest)
        # Exercise the real template before any expensive data transfer/read.
        preflight = ("import importlib.util,json;from transformers import AutoTokenizer;"
            "s=importlib.util.spec_from_file_location('core'," + repr(str(code / "src/tflt/loopscope/phase14_data.py")) + ");"
            "m=importlib.util.module_from_spec(s);s.loader.exec_module(m);"
            "t=AutoTokenizer.from_pretrained(" + repr(config["tokenizer_root"]) + ",local_files_only=True,trust_remote_code=False);"
            "r=m.tokenize_record(t,dict(question='Synthetic x + 1 = 2.',answer='Subtract one.',reference_answer='1'));"
            "print(json.dumps(dict(stage='tokenizer_preflight',total_tokens=r['total_tokens'],supervised_tokens=r['supervised_tokens'])))")
        run([python, "-c", preflight], "tokenizer_preflight", log=False)
        if config.get("reuse_source_root"):
            previous = Path(config["reuse_source_root"])
            prior = json.loads((previous / "source_manifest.json").read_text())
            if any(prior[k] != manifest[k] for k in ("repo", "revision", "source_file")):
                raise ValueError("REUSED_SOURCE_IDENTITY_MISMATCH")
            if Path(config["source_path"]) != previous / "raw/train.parquet":
                raise ValueError("REUSED_SOURCE_PATH_MISMATCH")
            size = Path(config["source_path"]).stat().st_size
            if size != config["reuse_source_bytes"]:
                raise ValueError("REUSED_SOURCE_SIZE_MISMATCH")
            write(evidence / "source_reuse.json", {"source_path": config["source_path"],
                "bytes": size, "revision": config["source_revision"], "fresh_inspect_required": True})
        else:
            size = download("https://huggingface.co/datasets/" + config["source_repo"] + "/resolve/" +
                            config["source_revision"] + "/" + config["source_file"], Path(config["source_path"]))
        write(evidence / "downloads_complete.json", {"source_bytes": size, "tokenizer_files": 5,
            "elapsed_seconds": time.monotonic() - started})
        script = str(code / "scripts/loopscope/phase14_data.py")
        for stage in ("inspect", "build", "verify"):
            argv = [python, script, stage, "--config", str(config_path), "--summary-only"]
            if stage == "verify":
                argv.append("--from-persisted-output")
            run(argv, stage)
        write(evidence / "complete.json", {"exit_code": 0, "elapsed_seconds": time.monotonic() - started,
            "independent_verifier_process": True, "output_root": str(output)})
        print(json.dumps({"stage": "attempt_complete", "run_id": config["run_id"], "exit_code": 0}), flush=True)
    except BaseException as exc:
        code = str(exc) if isinstance(exc, ValueError) and str(exc).isupper() and " " not in str(exc) else type(exc).__name__
        write(evidence / "failure.json", {"exit_code": 1, "error_type": type(exc).__name__, "error_code": code,
              "elapsed_seconds": time.monotonic() - started, "commands_completed": len(commands),
              "network_error": network_error(exc)})
        print(json.dumps({"stage": "attempt_failed", "error_type": type(exc).__name__, "error_code": code}), flush=True)
        return 1
    finally:
        signal.alarm(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
