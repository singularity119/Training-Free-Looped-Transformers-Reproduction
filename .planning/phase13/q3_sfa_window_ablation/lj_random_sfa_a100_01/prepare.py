"""Freeze the exact missing identities using the archived panel and independent OSS inventory."""
import csv
import json
from pathlib import Path
import re
import sys

run = Path(__file__).resolve().parent
base = run.parent
package = run / "package"
report = Path(sys.argv[1])
original = json.loads((base / "nebula01/mount_package/config.json").read_bytes())
previous = base / "lingjing_resume01"
config = json.loads((previous / "package/config.json").read_bytes())
assert config["groups"] == original["groups"]
panel = []
for name in ("gpqa_main", "mmlupro", "logiqa2", "bbh"):
    with (package / "inputs" / (name + ".jsonl")).open() as stream:
        panel.extend(json.loads(line) for line in stream)
ids = [row["identity"] for row in panel]
assert len(ids) == len(set(ids)) == 2163
with (report / "missing.csv").open(encoding="utf-8-sig") as f:
    partial = list(csv.DictReader(f))
indices = []
for item in partial:
    assert (item["window"], item["config"]) == ("[20,24)", "sfa_current_t_m2_l0.5")
    i = ids.index(item["identity"])
    assert all(str(panel[i][field]) == item[field] for field in ("bench", "bench_index", "source_index"))
    indices.append(i)
assert len(set(indices)) == len(indices) == 152
stored = []
for line in Path(sys.argv[2]).read_text().splitlines():
    match = re.search(r"/records/(\d{3})/(\d{5})\.json$", line)
    if match:
        rank, index = map(int, match.groups())
        assert rank == index % 80
        stored.append(index)
assert len(stored) == len(set(stored)) == 2011 and set(stored) == set(range(2163)) - set(indices)
with (report / "sealed_predictions.csv").open(encoding="utf-8-sig") as f:
    archived = {r["identity"] for r in csv.DictReader(f) if r["window"] == "[20,24)"
                and r["config"] == "sfa_current_t_m2_l0.5"}
assert archived == {ids[i] for i in stored}
groups = [dict(spec, original_group_index=i) for i, spec in enumerate(original["groups"]) if 13 <= i <= 21]
coverage = {(tuple(r["window"]), r["config"]): r["received"] for r in json.loads((report / "coverage.json").read_bytes())}
missing = {}
for spec in groups:
    i = spec["original_group_index"]
    cell = spec["config"]
    assert cell["direction_estimator"] == "sfa_power" and cell["k"] == 2
    needed = sorted(indices) if i == 13 else list(range(2163))
    assert coverage.get((tuple(spec["window"]), cell["group_id"]), 0) == 2163 - len(needed)
    missing[str(i)] = needed
assert len(groups) == 9 and sum(map(len, missing.values())) == 17456
mount = "/jindofs_temp/users/557030/tflt/q3rsfa01"
config.update(root=mount, output=mount+"/output", groups=groups, missing_only=True)
submission = json.loads((previous / "submission.json").read_bytes())
submission.update(job_name="expr_q3rsfa01_261204", quota_project="a100_agi_large",
                  entry_file=mount+"/bootstrap.py", training_start_params=" --config "+mount+"/config.json --execute",
                  model_task_desc="Qwen3-4B 随机窗 SFA K2 缺项续跑，9组17456条，复用星云2011条。")
def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
write(package / "config.json", config)
write(run / "submission.json", submission)
write(package / "missing_manifest.json", dict(panel_identities=ids, groups=groups, missing_indices=missing,
      total_generate=17456, total_reuse=2011))
print("verified 9 groups / 17456 missing / 2011 reusable")
