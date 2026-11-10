"""Read-only, project-wide Nebula admission for the current Gate B submitter."""
import datetime
import json
from pathlib import Path
import subprocess


CLI = "/Users/singularity/.nvm/versions/node/v22.23.2/bin/nebula-cli"
TERMINAL = {"successful", "success", "succeeded", "completed", "finished",
            "failed", "fail", "killed", "stopped", "canceled", "cancelled",
            "terminated", "deleted"}


def _json_payload(text):
    # The CLI may prepend progress text. Never include its raw response in an
    # exception: task list records can contain platform authentication fields.
    decoder = json.JSONDecoder()
    candidates = []
    for index, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            value, length = decoder.raw_decode(text, index)
        except ValueError:
            continue
        candidates.append((length - index, value))
    if not candidates:
        raise ValueError("NEBULA_LIST_JSON_UNPARSEABLE")
    value = max(candidates, key=lambda item: item[0])[1]
    if not isinstance(value, list):
        raise ValueError("NEBULA_LIST_UNVERIFIED_RESPONSE_SCHEMA")
    return value


def _read(path):
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        raise ValueError("LOCAL_SUBMISSION_RECORD_UNREADABLE:" + str(path)) from None
    if not isinstance(value, dict):
        raise ValueError("LOCAL_SUBMISSION_RECORD_SCHEMA:" + str(path))
    return value


def _unresolved_submissions(planning):
    unresolved = []
    excluded_lingjing = 0
    for marker in planning.rglob("submission_started.json"):
        started = _read(marker)
        config_path = marker.parent / "submission.json"
        config = _read(config_path) if config_path.exists() else {}
        command = started.get("command")
        executable = Path(str(command[0])).name if isinstance(command, list) and command else ""
        is_nebula = bool(config.get("nebula_project")) or executable == "nebula-cli"
        is_lingjing = (executable == "quakecmd" or
                       ("gpu_type" in config and "train_node_num" in config))
        if is_lingjing and not is_nebula:
            excluded_lingjing += 1
            continue
        receipt_path = marker.parent / "receipt.json"
        if receipt_path.exists():
            receipt = _read(receipt_path)
            if receipt.get("task_id"):
                continue
        exit_path = marker.parent / "client_exit.json"
        if exit_path.exists():
            outcome = _read(exit_path)
            # A network/client nonzero exit alone does not prove that the
            # service rejected creation. Only explicit rejection closes it.
            rejected = (outcome.get("creation_rejected") is True or
                        outcome.get("accepted") is False or
                        outcome.get("submission_created") is False)
            if rejected and outcome.get("exit_code", 0) != 0:
                continue
        unresolved.append(str(marker))
    return unresolved, excluded_lingjing


def check_admission(root, total, config):
    """Return safe evidence only after complete listing proves no active tasks.

    SecureAGI is broader than LoopScope. An active record without explicit
    project attribution is deliberately a manual admission question; its job
    name is never used to quietly exclude it from the 16-GPU project limit.
    """
    root = Path(root).resolve()
    if isinstance(total, bool) or not isinstance(total, (int, float)) or not 1 <= total <= 16 or int(total) != total:
        raise ValueError("NEBULA_PROJECT_GPU_LIMIT_16")
    if config.get("nebula_project") != "SecureAGI" or not config.get("job_name"):
        raise ValueError("NEBULA_ADMISSION_PROJECT_OR_JOB_NAME")
    if (root / "submission_started.json").exists() or (root / "receipt.json").exists():
        raise ValueError("SUBMISSION_ROOT_ALREADY_ATTEMPTED")
    repo = Path(__file__).resolve().parents[2]
    planning = repo / ".planning"
    if not planning.is_dir():
        raise ValueError("PROJECT_PLANNING_ROOT_MISSING")
    unresolved, excluded_lingjing = _unresolved_submissions(planning)
    if unresolved:
        raise ValueError("UNRESOLVED_LOCAL_ACCEPTANCE:" + json.dumps(unresolved))
    seen = set()
    status_counts = {}
    active = []
    duplicate = []
    page_counts = []
    # A short final page closes pagination. A repeated identity or 100 full
    # pages is an incomplete listing, never evidence of zero active requests.
    for page in range(1, 101):
        try:
            response = subprocess.run(
                [CLI, "task", "list", "--nebula_project", "SecureAGI",
                 "--page-num", str(page), "--page-size", "100", "--output", "json", "--silent"],
                capture_output=True, text=True, timeout=45)
        except (OSError, subprocess.TimeoutExpired):
            raise ValueError("NEBULA_LIST_QUERY_UNKNOWN_PAGE_" + str(page)) from None
        if response.returncode:
            raise ValueError("NEBULA_LIST_QUERY_FAILED_PAGE_" + str(page))
        rows = _json_payload(response.stdout)
        if len(rows) > 100:
            raise ValueError("NEBULA_LIST_PAGE_SIZE_UNEXPECTED")
        page_counts.append(len(rows))
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("NEBULA_LIST_ROW_SCHEMA")
            task_id, status = row.get("task_id"), row.get("status")
            if not isinstance(task_id, str) or not task_id or not isinstance(status, str) or not status:
                raise ValueError("NEBULA_LIST_ID_OR_STATUS_MISSING")
            if row.get("project") != "SecureAGI":
                raise ValueError("NEBULA_LIST_PROJECT_MISMATCH")
            if task_id in seen:
                raise ValueError("NEBULA_LIST_PAGINATION_REPEATED_ID")
            seen.add(task_id)
            status = status.lower()
            status_counts[status] = status_counts.get(status, 0) + 1
            safe = {"task_id": task_id, "status": status, "job_name": row.get("job_name")}
            if row.get("job_name") == config["job_name"]:
                duplicate.append(safe)
            if status not in TERMINAL:
                active.append(safe)
        if len(rows) < 100:
            break
    else:
        raise ValueError("NEBULA_LIST_PAGINATION_NOT_CLOSED")
    if duplicate:
        raise ValueError("NEBULA_JOB_NAME_ALREADY_EXISTS:" + json.dumps(duplicate))
    # SecureAGI also hosts the user's other research projects. Only an exact
    # locally reviewed receipt + output identity can exclude such a task.
    excluded_active = []
    attribution_path = root.parent / "project_attribution.json"
    if active and attribution_path.exists():
        entries = _read(attribution_path).get("other_project_tasks", [])
        for row in list(active):
            matches = [entry for entry in entries if entry.get("task_id") == row["task_id"]]
            if len(matches) != 1:
                continue
            entry = matches[0]
            external_receipt = _read(Path(entry["receipt_path"]))
            if (entry.get("project") == "LoopScope" or not entry.get("project")
                    or external_receipt.get("task_id") != row["task_id"]
                    or external_receipt.get("job_name") != row["job_name"]
                    or not entry.get("output") or external_receipt.get("output") != entry["output"]):
                raise ValueError("EXTERNAL_PROJECT_ATTRIBUTION_MISMATCH")
            excluded_active.append({**row, "project": entry["project"],
                                    "receipt_path": entry["receipt_path"], "output": entry["output"]})
            active.remove(row)
    prior_gpu = 0
    limit = 16
    counted = []
    probe = config["job_name"].startswith(("expr_msprobe_qwen4b_v1_ce_gpuadam8_", "expr_msprobe_qwen4b_v1_ce_gpuadam4to16_"))
    sp_probe = config["job_name"].startswith("expr_msprobe_qwen4b_v1_sp_gpuadam4to16_")
    if root.parent == planning / "phase14/gate_c" and (probe or sp_probe or config["job_name"].startswith("expr_ms124619_qwen4b_v1_sp_full_epoch1_")):
        limit = 32
        peer = "c4_full_sp_epoch1_20261106" if probe else "c3_full_ce_local_save_20261106"
        if probe and root.name.startswith("c6_ce_retry_"):
            peer = "c7_sp_gpuadam4to16_20261106"
        if sp_probe:
            peer = "c6_ce_gpuadam4to16_20261106"
        ce = _read(root.parent / peer / "receipt.json")
        for row in list(active):
            if row["task_id"] == ce["task_id"] and row["job_name"] == ce["job_name"] and ce["total_gpu"] == 16:
                prior_gpu += 16
                counted.append(row)
                active.remove(row)
    # Paired GPU-Adam epoch jobs: count the exact CE receipt when admitting SP.
    if root.parent == planning / "phase14/gate_c" and root.name in {
            "c8_pre_ce_adam8", "c8_pre_sp_adam8", "c8_epoch_ce_adam8", "c8_epoch_sp_adam8"}:
        limit = 32
        if "_sp_" in root.name:
            peer_receipt = _read(root.parent / root.name.replace("_sp_", "_ce_") / "receipt.json")
            for row in list(active):
                if (row["task_id"] == peer_receipt["task_id"] and row["job_name"] == peer_receipt["job_name"]
                        and peer_receipt["total_gpu"] == 16):
                    prior_gpu += 16
                    counted.append(row)
                    active.remove(row)
    if prior_gpu + total > limit:
        raise ValueError("PROJECT_GPU_LIMIT_EXCEEDED")
    if active:
        raise ValueError("ACTIVE_SECUREAGI_TASKS_REQUIRE_PROJECT_ATTRIBUTION:" + json.dumps(active))
    return {"checked_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "platform": "NEBULA", "project": "SecureAGI", "project_gpu_limit": limit,
            "pagination_closed": True, "page_counts": page_counts,
            "listed_task_count": len(seen), "status_counts": status_counts,
            "prior_nonterminal_gpu": prior_gpu, "counted_project_tasks": counted,
            "new_gpu": int(total), "total_gpu": prior_gpu + int(total),
            "unresolved_local_acceptance": 0, "excluded_lingjing_markers": excluded_lingjing,
            "excluded_other_project_active": excluded_active,
            "job_name_duplicate_count": 0, "root_previously_attempted": False}
