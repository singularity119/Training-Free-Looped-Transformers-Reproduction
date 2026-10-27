"""Explicit Docker CPU boundary for AutoLogi/LiveCodeBench execution.

No native execution fallback exists. Native subprocess, an env marker and the
official reliability_guard are never treated as isolation. Images must already
be built; candidate runs cannot fetch packages or use the network.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid

IMAGES = {
    "autologi": "loopscope-phase12-autologi:py3.12.14-v1",
    "livecodebench": "loopscope-phase12-lcb:py3.11.14-np2.2.5-v1",
}


def unavailable(reason, **details):
    return {"score_status": "environment_unavailable", "correct": None,
            "execution_complete": False, "completed": False, "valid_scoring": False,
            "candidate_executed": False, "reason": reason, **details}


def inventory():
    """Inventory only: never install/start a VM or change user configuration."""
    names = ("docker", "podman", "colima", "limactl", "nerdctl", "container")
    return {"executables": {name: shutil.which(name) for name in names},
            "docker_sockets": {path: Path(path).exists() for path in (
                "/var/run/docker.sock", str(Path.home() / ".docker/run/docker.sock"))},
            "desktop_apps": {path: Path(path).exists() for path in (
                "/Applications/Docker.app", "/Applications/OrbStack.app", "/Applications/Podman Desktop.app")},
            "host_execution_fallback": False}


class DockerSandbox:
    def __init__(self, assets_root, *, image_overrides=None):
        self.assets_root = Path(assets_root).resolve()
        self.images = dict(IMAGES, **(image_overrides or {}))

    def _run(self, benchmark, payload, timeout, *, decode_only=False):
        docker = shutil.which("docker")
        if docker is None:
            return unavailable("docker_cli_not_installed", inventory=inventory())
        # Restrict this local-only Gate to a local daemon, even if the user's
        # normal Docker context points at a remote SSH/TCP host.
        endpoint = os.environ.get("DOCKER_HOST")
        if endpoint is None:
            try:
                context = subprocess.run([docker, "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"],
                                         capture_output=True, text=True, timeout=5, check=False)
            except (OSError, subprocess.TimeoutExpired):
                return unavailable("local_docker_context_unavailable")
            if context.returncode:
                return unavailable("local_docker_context_unavailable")
            endpoint = context.stdout.strip()
        if not endpoint.startswith("unix://"):
            return unavailable("only_local_unix_docker_endpoint_authorized")
        docker_env = dict(os.environ, DOCKER_HOST=endpoint)
        # Narrow staging includes our adapters only, no repository, home,
        # credentials, other problems or original inference/scoring files.
        with tempfile.TemporaryDirectory(prefix="phase12-scoring-") as directory:
            app = Path(directory) / "app"
            modules = app / "tflt/loopscope"
            modules.mkdir(parents=True)
            (app / "tflt/__init__.py").write_text("")
            (modules / "__init__.py").write_text("")
            source = Path(__file__).parent
            for path in source.glob("phase12_followup_scoring*.py"):
                shutil.copyfile(path, modules / path.name)
            shutil.copyfile(source / "phase12_followup_logic.py", modules / "phase12_followup_logic.py")
            name = "phase12-scorer-" + uuid.uuid4().hex[:12]
            memory = "1g" if benchmark == "autologi" else "4g"
            runner = "autologi" if benchmark == "autologi" else "lcb"
            command = [docker, "run", "--rm", "--pull=never", "-i", "--name", name,
                "--network=none", "--read-only", "--user=65534:65534", "--cpus=1",
                "--memory=" + memory, "--memory-swap=" + memory, "--pids-limit=64",
                "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
                "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=268435456,mode=1777",
                "--tmpfs=/dev/shm:rw,noexec,nosuid,nodev,size=67108864,mode=1777",
                "--ulimit=nofile=256:256", "--ulimit=core=0:0",
                "--mount", f"type=bind,src={app},dst=/app,readonly",
                "--env=PYTHONPATH=/app", "--env=PYTHONDONTWRITEBYTECODE=1",
                "--env=HOME=/tmp", "--env=TMPDIR=/tmp", "--env=OMP_NUM_THREADS=1",
                "--env=OPENBLAS_NUM_THREADS=1", "--env=MKL_NUM_THREADS=1",
                "--env=PHASE12_ISOLATED_RUNNER=1", "--env=PHASE12_SCORING_ISOLATED=1"]
            if benchmark == "livecodebench":
                assets = self.assets_root / "livecodebench_assets"
                if not assets.is_dir():
                    return unavailable("pinned_lcb_source_assets_missing")
                command += ["--mount", f"type=bind,src={assets},dst=/scorer_assets,readonly"]
            command += [self.images[benchmark], "python", "-m",
                        "tflt.loopscope.phase12_followup_scoring_" + runner + "_runner"]
            if benchmark == "livecodebench":
                command += ["--scorer-assets", "/scorer_assets"]
            if decode_only:
                command += ["--decode-only"]
            try:
                result = subprocess.run(command, input=json.dumps(payload) + "\n", text=True,
                                        capture_output=True, timeout=timeout, check=False, env=docker_env)
            except subprocess.TimeoutExpired:
                # Killing a docker client does not kill its container. Remove
                # this exact owned container so the wall limit is real.
                cleanup = subprocess.run([docker, "rm", "-f", name], capture_output=True, timeout=10, env=docker_env)
                return unavailable("sandbox_outer_timeout", sandbox_exit="timeout",
                                   timeout_seconds=timeout, cleanup_exit_code=cleanup.returncode)
            if result.returncode:
                return unavailable("container_start_or_execution_failed", sandbox_exit=result.returncode,
                                   stderr_tail=result.stderr[-1000:])
            try:
                parsed = json.loads(result.stdout)
            except ValueError:
                return unavailable("invalid_isolated_runner_response", sandbox_exit=result.returncode)
            parsed["isolation"] = {"backend": "docker", "image": self.images[benchmark],
                "network": "none", "root_read_only": True, "user": "65534:65534", "cpus": 1,
                "memory": memory, "pids": 64, "tmpfs_mib": 256,
                "wall_seconds": timeout, "candidate_input": "single JSON on stdin",
                "mounts": ["minimal adapter runtime read-only"] +
                          (["pinned author scorer assets read-only"] if benchmark == "livecodebench" else [])}
            return parsed

    def autologi(self, request):
        return self._run("autologi", request, 25)

    def decode_lcb(self, scoring_row):
        return self._run("livecodebench", scoring_row, 60, decode_only=True)

    def livecodebench(self, request):
        if request["decision"].get("status") == "empty_code":
            return {"score_status": "format_failure", "correct": False, "valid_scoring": True,
                    "execution_complete": True, "candidate_executed": False}
        # Case count is obtained inside isolation, never by host pickle.loads.
        audit = self.decode_lcb(request["scoring_row"])
        if audit.get("schema_valid") is not True:
            return {**unavailable("private_decode_not_verified"), "decode_audit": audit}
        # Official inner join is exactly7*N+5;10s bounds container startup.
        result = self._run("livecodebench", request, audit["official_outer_candidate_seconds"] + 10)
        result["decode_audit"] = audit
        return result
