"""Print proposed identity-only panel; never select on prompt/gold/outcome."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT.parent / "资产"
GPQA = ASSETS / "报告/phase11/gate-d13-gpqa-output-review-20261022T110000/sealed/D11-raw"
INPUTS = ASSETS / "数据/phase12/gate_a_20261026T0910Z/package/inference"
TASKS = ("logical_deduction_five_objects", "tracking_shuffled_objects_five_objects",
         "boolean_expressions", "date_understanding")


def main():
    gpqa = []
    budget, prompt_lengths = set(), []
    for path in sorted(GPQA.glob("worker-*/native/complete/*.json")):
        artifact = json.loads(path.read_text())
        record = artifact["record"]
        gpqa.append({"identity": record["identity"], "source_index": record["canonical_index"]})
        budget.add(record["max_new_tokens"])
        prompt_lengths.append(artifact["telemetry"]["prefill_input_tokens"])
    gpqa.sort(key=lambda x: x["source_index"])
    assert len(gpqa) == 448
    assert [r["source_index"] for r in gpqa] == list(range(448))
    prefix = "github:idavidrein/gpqa@56686c06f5e19865c153de0fdb11be3890014df7:dataset/gpqa_main.csv:"
    assert all(r["identity"] == prefix + str(r["source_index"]) for r in gpqa)
    assert budget == {8192}
    def identities(name):
        # All target-gold columns live in separate files, which are never opened.
        return [{k: r[k] for k in ("identity", "source_index", "task")}
                for r in map(json.loads, (INPUTS / name).read_text().splitlines())]
    logiqa, bbh = identities("logiqa2.jsonl"), identities("bbh.jsonl")
    assert len(logiqa) == 1572 and len(bbh) == 6511
    strata = [("gpqa_main", gpqa, 128, str(GPQA)),
              ("logiqa2", logiqa, 256, str(INPUTS / "logiqa2.jsonl"))]
    strata.extend((task, [r for r in bbh if r["task"] == task], 64, str(INPUTS / "bbh.jsonl")) for task in TASKS)
    rng = np.random.Generator(np.random.PCG64(20261102))
    panel, sources = [], []
    for stratum, rows, n, path in strata:
        assert [r["source_index"] for r in rows] == list(range(len(rows)))
        assert len({r["identity"] for r in rows}) == len(rows)
        if stratum in TASKS:
            assert len(rows) == 250
        selected = sorted(map(int, rng.choice(len(rows), size=n, replace=False)))
        for j, index in enumerate(selected):
            row = rows[index]
            panel.append({"panel_index": len(panel), "stratum": stratum,
                          "identity": row["identity"], "source_index": row["source_index"],
                          "detailed_diagnostic": j < 8})
        sources.append({"stratum": stratum, "source": path, "source_count": len(rows),
                        "selected_count": n, "diagnostic_count": 8,
                        "input_available_locally": stratum != "gpqa_main"})
    assert len(panel) == len({r["identity"] for r in panel}) == 640
    assert sum(r["detailed_diagnostic"] for r in panel) == 48
    print(json.dumps({"summary": {"status": "PROPOSED_FOR_PLANNING_FREEZE",
        "numpy": np.__version__, "bit_generator": "PCG64", "seed": 20261102,
        "rng_scope": "one continuous stream in strata order below; planning approval requested",
        "selection": "choice without replacement over native source order; selected rows sorted by source_index; no deduplication",
        "sources": sources, "total": 640, "diagnostic_total": 48, "six_arm_generations": 3840,
        "max_new_tokens": 8192, "generation_token_ceiling": 31457280,
        "gpqa_historical_native_records": len(gpqa), "gpqa_historical_max_new_tokens": sorted(budget),
        "gpqa_historical_prefill_token_range": [min(prompt_lengths), max(prompt_lengths)],
        "selection_fields": ["identity", "source_index/canonical_index", "task"],
        "unavailable_input": "/jindofs_temp/users/557030/tflt/phase11/d11/20261021T185735Z/inputs/formal/instruct-pool.json"},
        "panel": panel}, ensure_ascii=False))


if __name__ == "__main__":
    main()
