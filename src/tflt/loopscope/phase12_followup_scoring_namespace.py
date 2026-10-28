"""Lingjing CPU namespace/cgroup-v1 scoring backend.

The outer process must be an authorized Linux uid-0 deployment process. Every
request enters a new mount/PID/network namespace and a new cgroup in each of the
cpu, memory and pids controllers. Only a minimal Python installation, adapter
files and (for LCB) the pinned author assets enter the read-only empty root.
No verifier, candidate or private decoder runs until ``probe()`` succeeds.
This module neither installs packages nor submits jobs and has no native
execution fallback. The marker consumed by the runners is an accidental-use
tripwire; measured namespace/mount/cgroup admission is the actual boundary.
"""
from __future__ import annotations

import ctypes
import errno
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid

from .phase12_followup_scoring_sandbox import DockerSandbox, unavailable


def _mounts():
    """Only real cgroup-v1 controller mounts qualify; a writable tmpfs does not."""
    found = {}
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        first, second = line.split(" - ", 1)
        fields, tail = first.split(), second.split()
        if tail[0] != "cgroup":
            continue
        controls = set(tail[2].split(","))
        point = Path(fields[4].replace("\\040", " "))
        for name in ("cpu", "memory", "pids"):
            if name in controls:
                found[name] = point
    if set(found) != {"cpu", "memory", "pids"}:
        raise RuntimeError("required_cgroup_v1_controller_mounts_missing")
    return found


class _Cgroups:
    def __init__(self, name, memory, mounts=None):
        self.paths = {}
        self.facts = {}
        self.cleanup_facts = {}
        cpuset = {}
        try:
            for controller, mount in (mounts or _mounts()).items():
                path = mount / name
                path.mkdir()
                self.paths[controller] = path
                for key in ("cpuset.mems", "cpuset.cpus"):
                    if (path / key).is_file():
                        before = (path / key).read_text().strip()
                        effective = key.replace("cpuset.", "cpuset.effective_")
                        inherited = next(((path.parent / candidate).read_text().strip()
                                          for candidate in (effective, key)
                                          if (path.parent / candidate).is_file()
                                          and (path.parent / candidate).read_text().strip()), None)
                        if inherited is None:
                            raise RuntimeError("parent_cpuset_has_no_effective_resources:" + key)
                        (path / key).write_text(inherited)
                        after = (path / key).read_text().strip()
                        if after != inherited:
                            raise RuntimeError("child_cpuset_readback_mismatch:" + key)
                        cpuset.setdefault(controller, {})[key] = {
                            "initial_child": before, "parent_effective": inherited, "child": after}
            desired = {"cpu": {"cpu.cfs_period_us": 100000, "cpu.cfs_quota_us": 100000},
                       "memory": {"memory.limit_in_bytes": memory}, "pids": {"pids.max": 64}}
            memory_path = self.paths["memory"]
            # Match Docker --memory-swap=memory where the kernel provides it.
            if (memory_path / "memory.memsw.limit_in_bytes").exists():
                desired["memory"]["memory.memsw.limit_in_bytes"] = memory
            elif (memory_path / "memory.swappiness").exists():
                desired["memory"]["memory.swappiness"] = 0
            else:
                raise RuntimeError("memory_swap_control_unavailable")
            for controller, settings in desired.items():
                path = self.paths[controller]
                for key, value in settings.items():
                    (path / key).write_text(str(value))
                actual = {key: int((path / key).read_text().strip()) for key in settings}
                if actual != settings:
                    raise RuntimeError("cgroup_limits_readback_mismatch")
                parent = {key: (path.parent / key).read_text().strip()
                          for key in settings if (path.parent / key).exists()}
                self.facts[controller] = {"path": str(path), "limits": actual,
                                          "parent_limits": parent, "cpuset_inheritance": cpuset.get(controller, {})}
        except BaseException:
            self.close()
            raise

    def enter(self):
        for path in self.paths.values():
            (path / "cgroup.procs").write_text(str(os.getpid()))

    def close(self):
        deadline = time.monotonic() + 4
        killed = set()
        while self.paths:
            live = set()
            for path in self.paths.values():
                try:
                    live.update(int(pid) for pid in (path / "cgroup.procs").read_text().split())
                except FileNotFoundError:
                    pass
            if not live:
                break
            for pid in live:
                try:
                    os.kill(pid, signal.SIGKILL)
                    killed.add(pid)
                except ProcessLookupError:
                    pass
            if time.monotonic() >= deadline:
                raise RuntimeError("owned_cgroup_cleanup_incomplete")
            time.sleep(.02)
        self.cleanup_facts = {"populated_after_cleanup": 0, "killed_process_count": len(killed)}
        for path in reversed(list(self.paths.values())):
            path.rmdir()
        self.paths.clear()


def _runtime_prefix(path):
    path = Path(path).resolve()
    if path.is_file():
        path = path.parent.parent
    executable = path / "bin/python3"
    if not executable.is_file():
        raise RuntimeError("runtime_prefix_requires_bin_python3")
    return path


def _system_libraries(prefix, report_path=None):
    """Resolve dynamic dependencies of the trusted prepared Python runtime.

    Python-build-standalone contains its non-system dependencies in the prefix.
    Host libraries referenced by it are bound individually at the original path;
    no host /usr, /etc, home, deployment root or whole filesystem is mounted.
    """
    libraries = set()
    reports = []
    # dlopen extensions may link libpython from the prepared installation.
    # Python itself already loaded it, but standalone `ldd extension.so` has no
    # such loaded-library context. Resolve against this exact prefix explicitly.
    loader_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                  "LD_LIBRARY_PATH": str(prefix / "lib")}
    binaries = [prefix / "bin/python3"]
    binaries += sorted(path for path in (prefix / "lib").rglob("*.so*") if path.is_file())
    for path in binaries:
        baseline = subprocess.run(["ldd", str(path)], capture_output=True, text=True, timeout=10,
                                  env={"PATH": loader_env["PATH"]})
        check = subprocess.run(["ldd", str(path)], capture_output=True, text=True, timeout=10,
                               env=loader_env)
        reports.append({"binary": str(path.relative_to(prefix)),
                        "baseline_missing": [line.strip() for line in baseline.stdout.splitlines() if "not found" in line],
                        "loader_search_path": loader_env["LD_LIBRARY_PATH"],
                        "exit_code": check.returncode, "stdout": check.stdout, "stderr": check.stderr})
        if report_path is not None:
            Path(report_path).write_text(json.dumps(reports, indent=2))
        if "not found" in check.stdout:
            missing = [line.strip() for line in check.stdout.splitlines() if "not found" in line]
            raise RuntimeError("trusted_runtime_dynamic_dependency_missing:" + str(path.relative_to(prefix)) + ":" + ";".join(missing))
        for match in re.finditer(r"(?:=>\s+|^\s*)(/[^\s()]+)", check.stdout, re.MULTILINE):
            library = Path(match.group(1))
            if not library.resolve().is_relative_to(prefix):
                libraries.add(str(library))
    return sorted(libraries)


def _checked(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise RuntimeError("namespace_setup_command_failed:" + command[0] + ":" + result.stderr[-300:])


def _bind(source, destination, *, directory=False):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if directory:
        destination.mkdir(exist_ok=True)
    else:
        destination.touch()
    _checked(["mount", "--bind", str(source), str(destination)])
    _checked(["mount", "-o", "remount,bind,ro,nodev,nosuid", str(destination)])


def _drop_privileges():
    libc = ctypes.CDLL(None, use_errno=True)
    # Drop every supported capability from the bounding set before changing uid.
    for number in range(64):
        if libc.prctl(24, number, 0, 0, 0) != 0 and ctypes.get_errno() != errno.EINVAL:
            raise OSError(ctypes.get_errno(), "capability_bounding_drop_failed")
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    if libc.prctl(38, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "no_new_privileges_failed")
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.umask(0o077)


def _inner(config_file):
    """Trusted namespace-init path; executes no data while preparing the root."""
    config = json.loads(Path(config_file).read_text())
    if os.geteuid() != 0:
        raise RuntimeError("namespace_setup_requires_outer_uid0")
    _checked(["mount", "--make-rprivate", "/"])
    root = Path(config["root"])
    _checked(["mount", "-t", "tmpfs", "-o", "size=33554432,mode=755,nodev,nosuid", "tmpfs", str(root)])
    for directory in ("opt/python", "app", "tmp", "dev/shm", "proc", "run", "etc"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    _bind(Path(config["runtime"]), root / "opt/python", directory=True)
    _bind(Path(config["app"]), root / "app", directory=True)
    if config.get("assets"):
        _bind(Path(config["assets"]), root / "scorer_assets", directory=True)
    for library in config["system_libraries"]:
        _bind(Path(library), root / library.lstrip("/"))
    for device in ("null", "urandom", "random"):
        # Device nodes are the only nodev exception, limited to these exact files.
        target = root / "dev" / device
        target.touch()
        _checked(["mount", "--bind", "/dev/" + device, str(target)])
        _checked(["mount", "-o", "remount,bind,ro,nosuid", str(target)])
    (root / "dev/fd").symlink_to("/proc/self/fd")
    (root / "dev/stdin").symlink_to("/proc/self/fd/0")
    (root / "dev/stdout").symlink_to("/proc/self/fd/1")
    (root / "dev/stderr").symlink_to("/proc/self/fd/2")
    for relative, size in (("tmp", 268435456), ("dev/shm", 67108864)):
        _checked(["mount", "-t", "tmpfs", "-o", f"size={size},mode=1777,nodev,nosuid,noexec",
                  "tmpfs", str(root / relative)])
    _checked(["mount", "-t", "proc", "-o", "ro,nodev,nosuid,noexec", "proc", str(root / "proc")])
    marker = {"backend": "linux_namespace_v1", "controller_limits": config["limits"],
              "source_commit": config.get("source_commit"), "namespace_setup_pid": os.getpid()}
    (root / "run/phase12-isolation.json").write_text(json.dumps(marker))
    (root / "etc/passwd").write_text("nobody:x:65534:65534:Scorer:/tmp:/nonexistent\n")
    _checked(["mount", "-o", "remount,ro,nodev,nosuid", str(root)])
    os.chroot(root)
    os.chdir("/tmp")
    _drop_privileges()
    clean_env = {"PATH": "/opt/python/bin", "HOME": "/tmp", "TMPDIR": "/tmp", "PYTHONPATH": "/app",
                 "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1",
                 "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "LANG": "C.UTF-8",
                 "PHASE12_ISOLATED_RUNNER": "1", "PHASE12_SCORING_ISOLATED": "1",
                 "PHASE12_ISOLATION_BACKEND": "linux_namespace_v1", "LD_LIBRARY_PATH": "/opt/python/lib"}
    os.execve("/opt/python/bin/python3", ["python3", "-s", *config["arguments"]], clean_env)


def _enter(config_file):
    """Trusted process entry; preserve errno instead of preexec_fn's opaque error."""
    config = json.loads(Path(config_file).read_text())
    evidence = []
    output = Path(config_file).with_name("cgroup_entry.json")
    for controller, facts in config["limits"].items():
        path = Path(facts["path"]) / "cgroup.procs"
        try:
            path.write_text(str(os.getpid()))
            evidence.append({"controller": controller, "entered": True})
        except OSError as error:
            evidence.append({"controller": controller, "entered": False,
                             "errno": error.errno, "error": str(error)})
            output.write_text(json.dumps(evidence))
            raise
        output.write_text(json.dumps(evidence))
    os.execvp(config["launch_command"][0], config["launch_command"])


PROBE_SOURCE = r'''
import errno,importlib.metadata,importlib.util,json,os,pathlib,platform,socket,sys
checks={"uid":os.geteuid(),"gid":os.getegid(),"python":platform.python_version(),
        "root_entries":sorted(os.listdir('/')),"environment_keys":sorted(os.environ)}
checks['namespaces']={name:os.readlink('/proc/self/ns/'+name) for name in ('mnt','pid','net')}
checks['pid']=os.getpid()
checks['dependencies']={name:importlib.metadata.version(name) for name in ('numpy','tqdm')
                        if importlib.util.find_spec(name) is not None}
checks['forbidden_paths_absent']=all(not pathlib.Path(p).exists() for p in
    ('/jindofs_temp','/root','/home','/sys','/var','/run/secrets','/.dockerenv'))
checks['network_interfaces']=[line.split(':')[0].strip() for line in
    pathlib.Path('/proc/net/dev').read_text().splitlines()[2:]]
s=socket.socket();s.settimeout(1)
try:s.connect(('1.1.1.1',443));checks['network_connect_blocked']=False
except OSError as e:checks['network_connect_blocked']=e.errno in (errno.ENETUNREACH,errno.EHOSTUNREACH,errno.ENETDOWN)
finally:s.close()
for name,path in [('root','/forbidden-write'),('runtime','/opt/python/forbidden-write'),('app','/app/forbidden-write')]:
 try:
  with open(path,'w') as f:f.write('x')
  checks[name+'_read_only']=False
 except OSError as e:checks[name+'_read_only']=e.errno==errno.EROFS
with open('/tmp/probe-write','w') as f:f.write('x')
checks['tmp_write_readback']=pathlib.Path('/tmp/probe-write').read_text()=='x'
checks['tmp_capacity_bytes']=os.statvfs('/tmp').f_blocks*os.statvfs('/tmp').f_frsize
checks['shm_capacity_bytes']=os.statvfs('/dev/shm').f_blocks*os.statvfs('/dev/shm').f_frsize
checks['process_controls']={line.split(':')[0]:line.split(':',1)[1].strip() for line in
    pathlib.Path('/proc/self/status').read_text().splitlines() if line.split(':')[0] in ('CapEff','CapBnd','NoNewPrivs')}
checks['cgroup_membership']=pathlib.Path('/proc/self/cgroup').read_text()
checks['mounts']=pathlib.Path('/proc/self/mountinfo').read_text()
print(json.dumps(checks))
'''


class NamespaceSandbox(DockerSandbox):
    """CPU-only backend admitted by a real trusted probe on this instance.

    ``python_autologi`` and ``python_lcb`` are prepared install prefixes (each
    containing bin/python3 and lib), or their trusted Python executables. The
    caller owns downloading/installing their fixed versions. ``work_root`` is a
    fresh local scratch directory, never a mounted credentials or gold root.
    The same object must first complete ``probe()`` successfully.
    """
    def __init__(self, scoring_root, *, python_autologi, python_lcb, work_root):
        super().__init__(scoring_root)
        self.runtimes = {"autologi": _runtime_prefix(python_autologi),
                         "livecodebench": _runtime_prefix(python_lcb)}
        self.work_root = Path(work_root).resolve()
        self.work_root.mkdir(parents=True, exist_ok=False)
        self._admitted = False
        self._libraries = {}
        self.probe_evidence = None
        self.controller_mounts = None
        self.controller_preparation = None

    def _prepare_controllers(self):
        """Create private bind views of existing task-scoped controller mounts.

        The deployment driver must already be in a new mount namespace. Bind
        remount changes only this new VFS mount's flags; no parent limit, global
        superblock flag, original controller mount or other task is modified.
        """
        original = os.environ.get("PHASE12_CPU_ORIGINAL_MOUNT_NS")
        current = os.readlink("/proc/self/ns/mnt")
        if original is None or current == original:
            raise RuntimeError("separate_outer_mount_namespace_required")
        _checked(["mount", "--make-rprivate", "/"])
        sources = _mounts()
        mounts, details = {}, {}
        for controller, source in sources.items():
            target = self.work_root / ("controller-" + controller)
            target.mkdir()
            _checked(["mount", "--bind", str(source), str(target)])
            _checked(["mount", "-o", "remount,bind,rw,nosuid,nodev,noexec", str(target)])
            mounts[controller] = target
            details[controller] = {"source": str(source), "private_bind": str(target),
                                   "statvfs_read_only": bool(os.statvfs(target).f_flag & os.ST_RDONLY)}
            if details[controller]["statvfs_read_only"]:
                raise RuntimeError("private_controller_bind_still_read_only:" + controller)
        self.controller_mounts = mounts
        self.controller_preparation = {"original_mount_namespace": original,
                                       "driver_mount_namespace": current,
                                       "global_mounts_or_parent_limits_modified": False,
                                       "controllers": details}

    def _invoke(self, benchmark, payload, timeout, *, mode="runner", decode_only=False):
        if sys.platform != "linux" or os.geteuid() != 0:
            return unavailable("linux_outer_uid0_required")
        if any(shutil.which(name) is None for name in ("unshare", "mount", "ldd")):
            return unavailable("namespace_setup_tools_missing")
        name = "phase12-scorer-" + uuid.uuid4().hex[:16]
        groups = None
        child = None
        result = None
        cleanup = None
        with tempfile.TemporaryDirectory(prefix=name + "-", dir=self.work_root) as directory:
            directory = Path(directory)
            root, app = directory / "root", directory / "app"
            root.mkdir()
            modules = app / "tflt/loopscope"
            modules.mkdir(parents=True)
            (app / "tflt/__init__.py").write_text("")
            (modules / "__init__.py").write_text("")
            source = Path(__file__).parent
            for path in source.glob("phase12_followup_scoring*.py"):
                shutil.copyfile(path, modules / path.name)
            shutil.copyfile(source / "phase12_followup_logic.py", modules / "phase12_followup_logic.py")
            (app / "probe.py").write_text(PROBE_SOURCE)
            (app / "timeout_probe.py").write_text(
                "import json,subprocess,sys,time\n"
                "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True)\n"
                "print(json.dumps({'trusted_child_spawned':True,'child_pid':child.pid}),flush=True)\n"
                "time.sleep(30)\n")
            runtime = self.runtimes[benchmark]
            if benchmark not in self._libraries:
                try:
                    self._libraries[benchmark] = _system_libraries(runtime, self.work_root / (benchmark + "_ldd.json"))
                except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                    return unavailable("trusted_runtime_dependency_inspection_failed", error_type=type(error).__name__,
                                       detail=str(error)[-2000:])
            runner = "autologi" if benchmark == "autologi" else "lcb"
            arguments = ["-m", "tflt.loopscope.phase12_followup_scoring_" + runner + "_runner"]
            if benchmark == "livecodebench":
                arguments += ["--scorer-assets", "/scorer_assets"]
            if decode_only:
                arguments += ["--decode-only"]
            if mode != "runner":
                arguments = ["/app/" + ("probe.py" if mode == "probe" else "timeout_probe.py")]
            try:
                memory = (1 if benchmark == "autologi" else 4) * 1024 ** 3
                groups = _Cgroups(name, memory, self.controller_mounts)
                config = {"root": str(root), "runtime": str(runtime), "app": str(app),
                          "assets": str(self.assets_root / "livecodebench_assets") if benchmark == "livecodebench" else None,
                          "system_libraries": self._libraries[benchmark], "limits": groups.facts,
                          "arguments": arguments}
                config_path = directory / "config.json"
                launch = ["unshare", "--mount", "--pid", "--net", "--fork", "--kill-child=SIGKILL",
                           sys.executable, "-m", "tflt.loopscope.phase12_followup_scoring_namespace", "_inner", str(config_path)]
                config["launch_command"] = launch
                config_path.write_text(json.dumps(config))
                command = [sys.executable, "-m", "tflt.loopscope.phase12_followup_scoring_namespace", "_enter", str(config_path)]
                env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                       "PYTHONPATH": str(source.parent.parent), "HOME": "/tmp"}
                child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         text=True, env=env, close_fds=True, start_new_session=True)
                try:
                    stdout, stderr = child.communicate(json.dumps(payload) + "\n", timeout=timeout)
                    if child.returncode:
                        result = unavailable("namespace_start_or_execution_failed", sandbox_exit=child.returncode,
                                             stderr_tail=stderr[-1500:])
                    else:
                        try:
                            result = json.loads(stdout)
                        except ValueError:
                            result = unavailable("invalid_isolated_runner_response", stdout_tail=stdout[-500:])
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    groups.close()
                    cleanup = dict(groups.cleanup_facts)
                    stdout, stderr = child.communicate(timeout=5)
                    result = unavailable("sandbox_outer_timeout", sandbox_exit="timeout", timeout_seconds=timeout)
                    if mode == "timeout":
                        try:
                            result["trusted_timeout_probe"] = json.loads(stdout)
                        except ValueError:
                            result["trusted_timeout_probe"] = {"trusted_child_spawned": False,
                                                               "stderr_tail": stderr[-500:]}
                result["isolation"] = {"backend": "linux_namespace_v1", "network": "new_namespace_no_route",
                                       "root_read_only": True, "user": "65534:65534", "cpus": 1,
                                       "memory_bytes": memory, "pids": 64, "tmpfs_mib": 256,
                                       "wall_seconds": timeout, "cgroup_limits": groups.facts,
                                       "runtime_prefix": str(runtime), "candidate_input": "single JSON on stdin",
                                       "outer_namespaces": {key: os.readlink("/proc/self/ns/" + key)
                                                            for key in ("mnt", "pid", "net")}}
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                result = unavailable("namespace_setup_or_resource_enforcement_failed", error_type=type(error).__name__,
                                     detail=str(error)[-1000:])
            finally:
                if child is not None and child.poll() is None:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                if groups is not None and groups.paths:
                    try:
                        groups.close()
                        cleanup = dict(groups.cleanup_facts)
                    except (OSError, RuntimeError) as error:
                        result = unavailable("owned_cgroup_cleanup_failed", detail=str(error)[-500:])
                if child is not None:
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        result = unavailable("namespace_launcher_reap_failed")
            result = result or unavailable("namespace_no_result")
            result["cleanup"] = cleanup
            entry_evidence = directory / "cgroup_entry.json"
            if entry_evidence.exists():
                result["cgroup_entry"] = json.loads(entry_evidence.read_text())
            return result

    def probe(self):
        """Run only trusted programs and record admission; never decode tests."""
        self._admitted = False
        try:
            self._prepare_controllers()
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            return {"isolation_verified": False, "backend": "linux_namespace_v1",
                    "candidate_executed": False, "private_payload_decoded": False,
                    "controller_preparation_error": str(error),
                    "error_type": type(error).__name__}
        checks = {}
        required_python = {"autologi": "3.12.14", "livecodebench": "3.11.14"}
        for benchmark in ("autologi", "livecodebench"):
            result = self._invoke(benchmark, {}, 30, mode="probe")
            controls = result.get("process_controls", {})
            membership = result.get("cgroup_membership", "")
            limit_info = result.get("isolation", {}).get("cgroup_limits", {})
            outer_namespaces = result.get("isolation", {}).get("outer_namespaces", {})
            namespace_changed = all(result.get("namespaces", {}).get(key) != outer_namespaces.get(key)
                                    for key in ("mnt", "pid", "net"))
            allowed_environment = {"PATH", "HOME", "TMPDIR", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE",
                "PYTHONUNBUFFERED", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LANG",
                "LC_CTYPE", "PHASE12_ISOLATED_RUNNER", "PHASE12_SCORING_ISOLATED", "PHASE12_ISOLATION_BACKEND", "LD_LIBRARY_PATH"}
            dependencies_valid = (benchmark != "livecodebench" or
                                  result.get("dependencies") == {"numpy": "2.2.5", "tqdm": "4.67.1"})
            own_membership = all(Path(value["path"]).name in membership for value in limit_info.values())
            valid = (result.get("uid") == 65534 and result.get("gid") == 65534
                     and result.get("python") == required_python[benchmark]
                     and result.get("pid") == 1 and namespace_changed and dependencies_valid
                     and set(result.get("environment_keys", ["unexpected"])) <= allowed_environment
                     and result.get("forbidden_paths_absent") is True
                     and result.get("network_interfaces") == ["lo"]
                     and result.get("network_connect_blocked") is True
                     and all(result.get(key + "_read_only") is True for key in ("root", "runtime", "app"))
                     and result.get("tmp_write_readback") is True
                     and 0 < result.get("tmp_capacity_bytes", 0) <= 268435456
                     and 0 < result.get("shm_capacity_bytes", 0) <= 67108864
                     and controls.get("NoNewPrivs") == "1"
                     and int(controls.get("CapEff", "1"), 16) == 0
                     and int(controls.get("CapBnd", "1"), 16) == 0
                     and set(limit_info) == {"cpu", "memory", "pids"} and own_membership
                     and result.get("cleanup", {}).get("populated_after_cleanup") == 0)
            checks[benchmark] = {"verified": valid, "evidence": result}
        timeout = self._invoke("autologi", {}, 5, mode="timeout")
        timeout_valid = (timeout.get("sandbox_exit") == "timeout"
                         and timeout.get("trusted_timeout_probe", {}).get("trusted_child_spawned") is True
                         and timeout.get("cleanup", {}).get("populated_after_cleanup") == 0)
        checks["timeout_cleanup"] = {"verified": timeout_valid, "evidence": timeout}
        self._admitted = all(check["verified"] for check in checks.values())
        self.probe_evidence = {"isolation_verified": self._admitted, "backend": "linux_namespace_v1",
                               "checks": checks, "controller_preparation": self.controller_preparation,
                               "candidate_executed": False, "private_payload_decoded": False}
        return self.probe_evidence

    def _run(self, benchmark, payload, timeout, *, decode_only=False):
        if not self._admitted:
            return unavailable("namespace_actual_probe_not_admitted")
        return self._invoke(benchmark, payload, timeout, decode_only=decode_only)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("_inner", "_enter"):
        raise SystemExit("This module is invoked only by NamespaceSandbox; no native runner fallback.")
    (_inner if sys.argv[1] == "_inner" else _enter)(sys.argv[2])
