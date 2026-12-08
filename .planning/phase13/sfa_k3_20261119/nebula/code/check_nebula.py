"""One read-only Nebula/OSS poll. The parent watch owns cadence and notifications."""
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys


CLI = Path("/Users/singularity/.nvm/versions/node/v22.23.2/bin/nebula-cli")
OSS = "/Users/singularity/.local/bin/ossutil"
WAIT = {"NEW", "READY", "WAITING", "QUEUING", "QUEUEING", "PENDING", "SUBMITTED",
        "CREATED", "INITIALIZING", "STARTING", "ACCEPTED"}
RUN = {"RUNNING", "EXECUTING"}
SUCCESS = {"SUCCESSFUL", "SUCCESS", "SUCCEEDED", "COMPLETED", "FINISHED"}
FAIL = {"FAILED", "FAIL", "KILLED", "STOPPED", "CANCELED", "CANCELLED", "ERROR", "TERMINATED"}
TERMINAL = SUCCESS | FAIL
SAFE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(path, record):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    tmp.replace(path)


def platform(receipt):
    tid, project = receipt["task_id"], receipt["project"]
    env = dict(os.environ, PATH=str(CLI.parent) + ":" + os.environ.get("PATH", ""))
    p = subprocess.run([str(CLI), "task", "get", tid, "--nebula_project", project,
                        "--output", "json"], capture_output=True, timeout=28, env=env)
    if p.returncode != 0:
        raise RuntimeError("platform_query")
    raw = json.loads(p.stdout)
    task = raw["task"]
    if task["task_id"] != tid or task["nebula_project"] != project:
        raise ValueError("task_identity")
    if receipt.get("job_name") and task.get("job_name") and task["job_name"] != receipt["job_name"]:
        raise ValueError("job_identity")
    app = raw.get("application") or {}
    ts = str(task.get("status") or "").upper()
    aps = str(app.get("status") or "").upper()
    status = ts if ts in TERMINAL else (aps or ts)
    state = ("success" if status in SUCCESS else "failed" if status in FAIL else
             "running" if status in RUN else "waiting" if status in WAIT else "unknown")
    return {"task_status": ts if SAFE.fullmatch(ts) else None,
            "application_status": aps if SAFE.fullmatch(aps) else None, "state": state}


def probe(uri):
    p = subprocess.run([OSS, "cat", uri, "--quiet", "--endpoint", "oss-cn-zhangjiakou.aliyuncs.com",
                        "--retry-times", "0", "--connect-timeout", "4", "--read-timeout", "9"],
                       capture_output=True, timeout=15)
    if p.returncode:
        if b"NoSuchKey" in p.stderr + p.stdout:
            return None
        raise RuntimeError("oss_query")
    return json.loads(p.stdout)


def sample_shards(deployment):
    """Use the producer's frozen work order, then filter, then stride by rank."""
    package = Path(deployment["mount_package"])
    config = json.loads((package / "config.json").read_text())
    groups = [c["group_id"] for c in config["cells"]]
    requested = None
    if config["missing_only"]:
        entries = json.loads((package / "missing_keys.json").read_text())
        requested = {tuple(k) for k in entries}
        if len(requested) != len(entries):
            raise ValueError("duplicate_missing_keys")
    world = deployment["world"]
    nodes = deployment["nodes"]
    per_node = deployment["cards_per_node"] * deployment["packing"]
    if world != nodes * per_node:
        raise ValueError("inconsistent_topology")
    shards = {n * per_node: {} for n in range(nodes)}
    selected = index = 0
    for filename in ("gpqa_main", "mmlupro", "logiqa2", "bbh"):
        with (package / "inputs" / (filename + ".jsonl")).open() as rows:
            for line in rows:
                row = json.loads(line)
                for group in groups:
                    key = row["bench"], row["identity"], group
                    if requested is None or key in requested:
                        rank = selected % world
                        if rank in shards:
                            shards[rank][index] = key
                        selected += 1
                    index += 1
    if requested is not None and selected != len(requested):
        raise ValueError("missing_keys_outside_panel")
    return shards


def summarize(path, data, expected_key=None):
    if "/records/" in path:
        rank = int(Path(path).parents[1].name.split("-")[1])
        i = int(Path(path).stem)
        count = data["generated_token_count"]
        key = (data["bench"], data["identity"], data["group_id"])
        if (key != expected_key or data["status"] != "OK" or data["rank"] != rank or data["work_index"] != i or
                type(count) is not int or not 0 < count <= 8192 or
                len(data["generated_token_ids"]) != count or data["target_gold_loaded"] is not False):
            raise ValueError("unexpected_sample_record")
        diag = data["diagnostics"]
        proof = data["runtime_evidence"]
        if not (diag["direction_estimator"] == "sfa_power" and diag["fit_count"] in (1, 3)
                and diag["decode_refits"] == 0 and diag["fit_error_count"] == 0
                and diag["bank_released"] and proof["prefill_count"] == 1
                and proof["cache_growth_closed"] and proof["decode_count"] == count - 1):
            raise ValueError("sample_runtime")
        return dict(rank=rank, work_index=i, bench=key[0], identity=key[1], group_id=key[2],
                    generated_token_count=count,
                    fit_count=diag["fit_count"], decode_count=proof["decode_count"],
                    cache_growth_closed=True)
    if path.endswith("environment.json"):
        return {k: data[k] for k in ("rank", "world", "gpu", "torch", "transformers",
                                     "cuda", "dtype", "model", "model_revision") if k in data}
    if path.endswith("failure.json"):
        # Full exceptions and submitted command lines can contain source text or secrets.
        return {"failure_marker": True, **{k: data[k] for k in ("rank", "node", "work_index", "completed")
                                           if type(data.get(k)) is int}}
    return {"visible": True, **{k: data[k] for k in ("node", "cards", "workers", "completed", "assigned",
                                                      "assigned_before_resume", "verified_previous")
                                if type(data.get(k)) is int}}


def active_output(node, pointer):
    if pointer is None:
        return 0, "output"
    generation = pointer["generation"]
    if type(generation) is not int or generation < 0 or pointer.get("node", node) != node:
        raise ValueError("generation_pointer")
    name = "output" if generation == 0 else f"output-g{generation}-node{node}"
    if pointer["output_name"] != name:
        raise ValueError("generation_output")
    return generation, name


def sample_outputs(run, snapshot, deployment, first):
    root = deployment["oss_root"].rstrip("/")
    shards = sample_shards(deployment)
    misses, errors, invalid = [], [], []
    visible = snapshot["sampled_markers"]
    nodes = range(deployment["nodes"])
    pointers = {n: f"output/node-{n}/active_generation.json" for n in nodes}

    def read(paths):
        result = {}
        with ThreadPoolExecutor(max_workers=16) as pool:
            jobs = {path: pool.submit(probe, root + "/" + path) for path in paths}
            for path, job in jobs.items():
                try:
                    result[path] = job.result()
                    if result[path] is None:
                        misses.append(path)
                except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
                    errors.append(dict(path=path, error_type=type(exc).__name__))
        return result

    pointer_data = read(pointers.values())
    active, paths, records, marker_ranks = {}, {}, {}, {}
    for node, path in pointers.items():
        if path not in pointer_data:
            continue
        generation, output = active[node] = active_output(node, pointer_data[path])
        for name in ("startup", "complete", "failure"):
            paths[f"{output}/node-{node}/{name}.json"] = node
        rank = node * deployment["cards_per_node"] * deployment["packing"]
        shard = shards[rank]
        if not shard:
            continue
        worker = f"{output}/worker-{rank}"
        for name in ("environment", "failure", "complete"):
            paths[f"{worker}/{name}.json"] = node
        if generation == 0:
            i = next(iter(shard))
            records[f"{worker}/records/{i:06d}.json"] = node, shard[i]
        else:
            paths[f"{worker}/resume.json"] = node
            marker = f"{worker}/first_record.json"
            paths[marker] = node
            marker_ranks[marker] = rank

    objects = read([*paths, *records])
    extra = {}
    for path, rank in marker_ranks.items():
        raw = objects.get(path)
        if raw is None:
            continue
        try:
            i = raw["work_index"]
            key = shards[rank][i]
            if type(i) is not int or raw["rank"] != rank or tuple(raw[k] for k in
                    ("bench", "identity", "group_id")) != key:
                raise ValueError("first_record_outside_shard")
            extra[str(Path(path).parent / "records" / f"{i:06d}.json")] = paths[path], key
        except (KeyError, TypeError, ValueError):
            invalid.append(path)
    if extra:
        objects.update(read(extra))
        records.update(extra)

    for path, raw in objects.items():
        if raw is None or path in invalid:
            continue
        try:
            visible[path] = summarize(path, raw, records[path][1] if path in records else None)
        except (TypeError, KeyError, IndexError, ValueError):
            invalid.append(path)
    failures = [path for path in visible if path.endswith("/failure.json")]
    # A platform restart may publish its pointer in the middle of this poll.
    issues = set(failures + invalid)
    affected = {paths[p] if p in paths else records[p][0] for p in issues}
    recheck = read(pointers[n] for n in affected) if affected else {}
    stale = []
    for node in affected:
        path = pointers[node]
        if path not in recheck or active_output(node, recheck[path]) != active[node]:
            for issue in issues:
                if (paths[issue] if issue in paths else records[issue][0]) == node:
                    stale.append(issue)
    failures = [p for p in failures if p not in stale]
    invalid = [p for p in invalid if p not in stale]
    for path, (node, _) in records.items():
        if path not in visible:
            continue
        generation, output = active[node]
        evidence = dict(task_id=snapshot["task_id"], project=snapshot["project"], oss_root=root,
                        observed_at=now(), node=node, generation=generation, output_name=output,
                        sample_object=path, **visible[path])
        if first is None:
            save(run / "first_generation.json", evidence)
            first = evidence
        if generation > 0:
            event_path = run / f"first_generation_node{node}_g{generation}.json"
            if not event_path.exists():
                save(event_path, evidence)

    snapshot.update(active_outputs={n: out for n, (_, out) in active.items()},
                    not_yet_visible=misses, oss_query_errors=errors, invalid_samples=invalid,
                    visible_failures=failures, unconfirmed_or_superseded_issues=stale)
    return first


def observe(run):
    receipt = json.loads((run / "receipt.json").read_text())
    tid, project = receipt["task_id"], receipt["project"]
    if not SAFE.fullmatch(tid) or not SAFE.fullmatch(project):
        raise ValueError("local_receipt")
    deployment = json.loads((run / "deployment.json").read_text())
    oss_root = deployment["oss_root"].rstrip("/")
    if not oss_root.startswith("oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/"):
        raise ValueError("bad_oss_root")
    snapshot = dict(task_id=tid, project=project, observed_at=now(), sampled_markers={})
    first_path = run / "first_generation.json"
    first = json.loads(first_path.read_text()) if first_path.is_file() else None
    if first and (first["task_id"] != tid or first["oss_root"] != oss_root):
        raise ValueError("attempt_changed_under_monitor")
    try:
        snapshot.update(platform(receipt))
    except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        snapshot.update(state="query_error", error_type=type(exc).__name__)
    tasks = [dict(id="nebula-" + tid, state=snapshot["state"])]
    if snapshot["state"] in {"running", "success", "failed"}:
        first = sample_outputs(run, snapshot, deployment, first)
        failures, bad = snapshot["visible_failures"], snapshot["invalid_samples"]
        if (failures or bad) and snapshot["state"] != "failed":
            for output in sorted({p.split("/")[0] for p in failures + bad}):
                task = "producer-" + tid + ("" if output == "output" else "-" + output)
                tasks.append(dict(id=task, state="failed", evidence_revision=(
                    "failure_marker" if any(p.startswith(output + "/") for p in failures) else "invalid_sample")))
        elif snapshot["oss_query_errors"] and snapshot["state"] == "running":
            tasks.append(dict(id="oss-sample-" + tid, state="query_error"))
        elif snapshot["state"] == "running":
            tasks.append(dict(id="oss-sample-" + tid, state="running"))
    snapshot["first_generation_visible"] = first is not None
    save(run / "monitor.json", snapshot)
    return dict(tasks=tasks, validation="pending")


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    if not directory.is_absolute():
        raise SystemExit("expected_absolute_run_directory")
    try:
        print(json.dumps(observe(directory)))
    except Exception as error:
        # No raw exceptions or subprocess output in stdout or stderr.
        raise SystemExit("checker_" + type(error).__name__) from None
