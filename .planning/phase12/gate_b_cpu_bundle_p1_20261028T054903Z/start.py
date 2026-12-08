#!/usr/bin/env python3
"""Trusted capability probe only: no candidate code or private-payload decoding."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
import uuid


def command(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=10,
                                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp"})
        return {"command": args, "exit_code": result.returncode,
                "stdout": result.stdout[-3000:], "stderr": result.stderr[-2000:]}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": args, "error_type": type(error).__name__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    output = args.root / "probe"
    output.mkdir(exist_ok=False)
    started = time.monotonic()
    report = {"scope": "trusted_capability_probe_only", "candidate_executed": False,
              "private_payload_decoded": False, "python": platform.python_version(),
              "system": platform.system(), "machine": platform.machine(),
              "uid": os.geteuid(), "cpu_count": os.cpu_count(),
              "world_size": os.environ.get("WORLD_SIZE"),
              "gpu_devices_present": bool(list(Path("/dev").glob("nvidia[0-9]*"))),
              "executables": {name: shutil.which(name) for name in
                              ("docker", "podman", "bwrap", "nsjail", "unshare", "prlimit")},
              "sockets": {p: Path(p).exists() for p in
                          ("/var/run/docker.sock", "/run/podman/podman.sock")}}
    status = Path("/proc/self/status")
    if status.exists():
        report["process_controls"] = [line for line in status.read_text().splitlines()
                                      if line.split(":")[0] in
                                      ("CapEff", "CapBnd", "NoNewPrivs", "Seccomp")]
    report["namespaces"] = {name: os.readlink("/proc/self/ns/" + name)
                            for name in ("user", "mnt", "pid", "net")}
    report["cgroup_membership"] = Path("/proc/self/cgroup").read_text()
    control_files = ("cgroup.controllers", "cgroup.subtree_control", "cpu.max",
                     "memory.max", "pids.max")
    cgroup = Path("/sys/fs/cgroup")
    report["cgroup_root"] = {name: (cgroup / name).read_text().strip()
                             for name in control_files if (cgroup / name).is_file()}
    trial = cgroup / ("phase12-probe-" + uuid.uuid4().hex[:12])
    try:
        trial.mkdir()
        report["child_cgroup_created"] = True
        report["child_cgroup_controls"] = {name: {"present": (trial / name).exists(),
                                                 "writable": os.access(trial / name, os.W_OK)}
                                            for name in ("cpu.max", "memory.max", "pids.max", "cgroup.kill")}
    except OSError as error:
        report["child_cgroup_created"] = False
        report["cgroup_error"] = {"type": type(error).__name__, "errno": error.errno}
    finally:
        if trial.exists():
            trial.rmdir()
    if shutil.which("unshare"):
        report["unshare_user_mount_pid_net"] = command(
            [shutil.which("unshare"), "--user", "--map-root-user", "--mount", "--pid", "--net", "--fork", "/bin/true"])
        if os.geteuid() == 0:
            report["unshare_root_mount_pid_net"] = command(
                [shutil.which("unshare"), "--mount", "--pid", "--net", "--fork", "/bin/true"])
    for name in ("docker", "podman", "bwrap", "nsjail"):
        if report["executables"][name]:
            report[name + "_version"] = command([report["executables"][name], "--version"])
    report["elapsed_seconds"] = time.monotonic() - started
    report["isolated_execution_verified"] = False
    report["next_step"] = "executor_readback_and_select_actual_isolation_backend"
    (output / "capabilities.json").write_text(json.dumps(report, indent=2))
    terminal = {"status": "CAPABILITY_PROBE_COMPLETE", "candidate_executed": False,
                "private_payload_decoded": False, "capabilities": str(output / "capabilities.json")}
    (args.root / "probe_complete.json").write_text(json.dumps(terminal, indent=2))
    print(json.dumps(terminal), flush=True)


if __name__ == "__main__":
    main()
