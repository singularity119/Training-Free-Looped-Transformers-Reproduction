"""CPU checks of application deadline and dependency installation boundaries."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts/loopscope/phase13_2"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_deadline_reduces_budget_after_queue_or_init():
    remaining = load("run_bounded").remaining_timeout
    assert remaining(2500, 1000) == 1440
    assert remaining(2500, 2200) == 295
    assert remaining(2500, 2498) == 0
    assert remaining(2500, 2600) == 0


def test_expired_entry_starts_no_pip_or_model(tmp_path):
    result = subprocess.run([sys.executable, str(SCRIPTS / "run_bounded.py"),
        "--checkpoint", "/does/not/exist", "--representatives", "/does/not/exist",
        "--attempt-dir", str(tmp_path / "attempt"), "--deadline-unix", "1"],
        capture_output=True, text=True, timeout=10)
    assert result.returncode == 124
    state = json.loads((tmp_path / "attempt/process_exit.json").read_text())
    assert state["child_started"] is False
    assert not (tmp_path / "attempt/deps").exists()


def test_installer_uses_overlay_without_dependency_resolution(tmp_path):
    command = load("bootstrap_env").pip_command("python", tmp_path / "deps", SCRIPTS / "requirements_gpu.txt")
    assert command[command.index("--target") + 1] == str(tmp_path / "deps")
    assert "--no-deps" in command and "--isolated" in command
    assert "--only-binary=:all:" in command
    names = {line.split("==")[0].lower().replace("_", "-")
             for line in (SCRIPTS / "requirements_gpu.txt").read_text().splitlines()
             if line and not line.startswith("#")}
    assert not names.intersection({"torch", "triton", "flash-linear-attention", "causal-conv1d"})
    assert not any(name.startswith("nvidia-") for name in names)


def test_dependencies_use_fresh_container_local_directory(monkeypatch):
    module = load("bootstrap_env")
    calls = []
    def mkdtemp(**kwargs):
        calls.append(kwargs)
        return "/tmp/p132b_deps_fixture"
    monkeypatch.setattr(module.tempfile, "mkdtemp", mkdtemp)
    target = module.create_local_dependencies()
    assert calls == [{"prefix": "p132b_deps_", "dir": "/tmp"}]
    command = module.pip_command("python", target, SCRIPTS / "requirements_gpu.txt")
    assert command[command.index("--target") + 1] == "/tmp/p132b_deps_fixture"
    assert not any("jindofs" in arg for arg in command)


def test_timeout_terminates_owned_group_and_never_claims_platform_release(tmp_path, monkeypatch):
    module = load("run_bounded")
    waits, signals = [], []
    class Child:
        pid = 12345
        def wait(self, timeout=None):
            waits.append(timeout)
            if len(waits) <= 2:
                raise subprocess.TimeoutExpired("fixture", timeout)
            return -9
    monkeypatch.setattr(module.subprocess, "Popen", lambda *args, **kwargs: Child())
    monkeypatch.setattr(module.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    monkeypatch.setattr(module.time, "time", lambda: 2200)
    monkeypatch.setattr(sys, "argv", ["run_bounded.py", "--checkpoint", "/unused",
        "--representatives", "/unused", "--attempt-dir", str(tmp_path / "attempt"),
        "--deadline-unix", "2500"])
    assert module.main() == 124
    assert waits == [295, 5, None]
    assert signals == [(12345, module.signal.SIGTERM), (12345, module.signal.SIGKILL)]
    launch = json.loads((tmp_path / "attempt/launch.json").read_text())
    assert launch["install_included"] and not launch["platform_allocation_bound"]


@pytest.mark.parametrize("allocation", [4, 8])
def test_four_gpu_entry_maps_first_platform_device_without_distributed_work(monkeypatch, allocation):
    module = load("cloud_entry")
    monkeypatch.setattr(sys, "argv", ["entry", "--checkpoint", "/model", "--attempt-dir", "/unused", "--deadline-unix", "1", "--allocated-gpus", str(allocation), "--kernel-policy", "fused"])
    for key in ("RANK", "LOCAL_RANK", "OMPI_COMM_WORLD_RANK"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,4,5,6")
    calls = []
    monkeypatch.setattr(module.subprocess, "call", lambda cmd, env: calls.append((cmd, env)) or 0)
    assert module.main() == 0
    assert calls[0][1]["CUDA_VISIBLE_DEVICES"] == "3"
    assert calls[0][1]["P132_ALLOCATED_GPUS"] == str(allocation)
    assert calls[0][0][-2:] == ["--kernel-policy", "fused"]
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert module.main() == 0
    assert len(calls) == 1
