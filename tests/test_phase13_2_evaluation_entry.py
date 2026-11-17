"""Two-node routing and formal-admission handoff tests without model imports."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ENTRY = Path(__file__).parents[1] / "scripts/loopscope/phase13_2/evaluation_entry.py"
spec = importlib.util.spec_from_file_location("p132_evaluation_entry_test", ENTRY)
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


def test_two_leaders_and_disjoint_complete_worker_assignment():
    leaders = []
    for rank in range(16):
        node, leader = entry.node_binding({"RANK": str(rank), "LOCAL_RANK": str(rank % 8),
                                          "WORLD_SIZE": "16", "LOCAL_WORLD_SIZE": "8"})
        if leader:
            leaders.append((rank, node))
    assert leaders == [(0, 0), (8, 1)]
    for packing in (1, 2, 4):
        indices = [(node * 8 + device) * packing + slot
                   for _, node in leaders for device in range(8) for slot in range(packing)]
        assert indices == list(range(16 * packing))
    with pytest.raises(ValueError):
        entry.node_binding({"RANK": "8", "LOCAL_RANK": "1", "WORLD_SIZE": "16", "LOCAL_WORLD_SIZE": "8"})


def test_wait_for_complete_admission_and_observe_failed_peer(tmp_path, monkeypatch):
    ready, failure = tmp_path / "formal_admission.json", tmp_path / "status.json"
    ready.write_text("{")
    monkeypatch.setattr(entry.time, "time", lambda: 1.)
    payload = {"status": "ADMITTED", "packing": 2, "workers": 32, "deadline_unix": 100.}
    monkeypatch.setattr(entry.time, "sleep", lambda _: ready.write_text(json.dumps(payload)))
    assert entry.read_when_ready(ready, [failure], 10.) == payload
    failure.write_text(json.dumps({"exit_code": 1, "status": "FAILED"}))
    with pytest.raises(RuntimeError, match="peer failed"):
        entry.read_when_ready(ready, [failure], 10.)
    with pytest.raises(TimeoutError):
        entry.read_when_ready(ready, [failure], .5)


def test_packing_memory_admission_has_context_and_transient_headroom():
    gib = 1024 ** 3
    assert entry.packing_candidates(10 * gib, 80 * gib) == [2, 4]
    assert entry.packing_candidates(20 * gib, 80 * gib) == [2]
    assert entry.packing_candidates(40 * gib, 80 * gib) == []


def test_only_formal_workers_reuse_retained_admission_predictions(tmp_path):
    args = SimpleNamespace(checkpoint=Path("/model"), window_start=15,
                           prior_root=[Path("/old_attempt")], attempt_dir=tmp_path)
    formal = entry.worker_command(Path("/bundle"), args, "full", tmp_path / "worker", 17, 32)
    assert formal[formal.index("--worker-index") + 1] == "17"
    assert formal[formal.index("--worker-count") + 1] == "32"
    prior = [formal[i + 1] for i, part in enumerate(formal) if part == "--prior-root"]
    assert prior == ["/old_attempt", str(tmp_path / "node-0/admission")]
    probe = entry.worker_command(Path("/bundle"), args, "packing_probe", tmp_path / "probe")
    assert str(tmp_path / "node-0/admission") not in probe
