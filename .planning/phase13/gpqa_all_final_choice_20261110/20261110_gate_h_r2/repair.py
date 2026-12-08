"""Rebuild presentation and metadata from the sealed Gate H deliverables."""
from collections import Counter
from pathlib import Path
import sys

R2 = Path(__file__).resolve().parent
FIRST = R2.parent / "20261110_gate_h"
sys.path.insert(0, str(FIRST))
from catalog import INVENTORY, NEW448, PHASE14, entries, grid_names
from prepare import D4, read, rows
from score import OUT as ORIGINAL, csv_write, save
from verify import csv_rows


OUT = ORIGINAL / "phase11_phase13_r2"
ADAPTED = "v1 + Gate H thinking 区域适配（首闭合后）"
REGION_BATCHES = {"D9", "D10", "D14"}


def unique_by(records, fields):
    index = {tuple(x[k] for k in fields): x for x in records}
    assert len(index) == len(records)
    return index


def verify_configurations(metadata):
    d4 = read(D4 / "manifest.json")["cells"]
    old = read(INVENTORY / "configuration_inventory.json")
    for batch, configs in (("D4", [x["configuration"] for x in d4]),
                           ("D/2048", old["D-2048-S0.json"])):
        assert len(configs) == 18
        for c in configs:
            row = metadata[batch, c["cell_id"]]
            assert row["k"] == (c["k"] or "")
            assert row["policy"] == (c["direction_policy"] or c["arm"].lower())
            assert row["strength"] == (f'λ={c["strength"]}' if c["strength"] else "")
    for row in metadata.values():
        batch, cell = row["batch"], row["cell"]
        if batch == "D3 pilot" or batch.startswith("D5 "):
            anchor = metadata["D4", cell]
            assert all(row[key] == anchor[key] for key in ("configuration", "k", "policy", "strength"))
        if batch in ("D6", "D8"):
            prefix = cell.split("_")[0]
            known = {"native": "native", "fixed_t0_k3_l09": "fixed_t0", "current_t_k2_l05": "current_t"}
            if batch == "D6":
                assert prefix in ("cot", "direct")
                known = {"native": "native", "loop": "loop", "current": "current_t", "fixed": "fixed_t0"}
                assert row["policy"] == known[cell.split("_")[1]]
                if cell.endswith(("full", "prefill")):
                    assert row["scope"] == cell.rsplit("_", 1)[1]
            else:
                assert row["policy"] == known[cell]
    names = Counter((r["batch"], r["prompt"], r["configuration"]) for r in metadata.values())
    assert max(names.values()) == 1
    assert Counter(x["policy"] for x in metadata.values() if x["batch"] == "D4") == {
        "native": 1, "loop": 2, "fixed_t0": 6, "current_t": 6, "lag1": 3,
    }


def main():
    meta = unique_by(entries(include_phase14=False), ("batch", "cell"))
    verify_configurations(meta)
    def scoped_csv(name):
        return [x for x in csv_rows(ORIGINAL / name) if x["batch"] != PHASE14]

    old_summary = unique_by(scoped_csv("summary.csv"), ("batch", "cell"))
    old_inventory = unique_by(scoped_csv("inventory.csv"), ("batch", "cell"))
    assert set(old_inventory) == set(meta)
    unique = set()
    closed_gate = Counter()
    for p in rows(FIRST / "predictions_sealed.jsonl"):
        if p["batch"] == PHASE14:
            continue
        pair = p["batch"], p["cell"], p["identity"]
        assert pair not in unique
        unique.add(pair)
        if p["reason"] == "no_completed_think_boundary":
            closed_gate[p["batch"], p["cell"]] += 1
    full_configs = Counter((b, c) for b, c, _ in unique)
    assert len(unique) == 25536 and len(full_configs) == 57
    assert set(full_configs.values()) == {448} and len({b for b, _ in full_configs}) == 8

    def attach(meta, old):
        b, c = meta["batch"], meta["cell"]
        rule = (ADAPTED if b in REGION_BATCHES else
                "明确最终选择 v1（Gate G 封存）" if b == NEW448 else "明确最终选择 v1")
        return dict(meta, score_rule=rule if (b, c) in old_summary else "",
                    no_think_close_U=closed_gate[b, c] if b in REGION_BATCHES and (b, c) in old_summary else "",
                    **{k: v for k, v in old.items() if k not in meta})

    summary = [attach(r, old_summary[key]) for key, r in meta.items() if key in old_summary]
    inv = [attach(r, old_inventory[key]) for key, r in meta.items()]
    missing = [r for r in inv if r["missing_source"]]
    rekey = dict(meta)
    for (b, c), r in meta.items():
        if c.startswith("gpqa_main-"):
            rekey[b, grid_names(c)] = r
    appendix = []
    for old in scoped_csv("old_appendix.csv"):
        batch, historical_cell = old["batch"], old["configuration"]
        row = rekey[batch, historical_cell]
        source_batch = "D4" if batch == "D5 reference0" else batch
        v1 = old_summary.get((source_batch, row["cell"]))
        n, old_c = int(old["N"]), int(old["old_C"])
        v1_c = int(v1["C"]) if v1 else None
        if v1:
            assert int(v1["N"]) == n
        appendix.append(dict(
            batch=batch, configuration=row["configuration"], cell=row["cell"], historical_cell=historical_cell,
            old_rule=old["old_rule"], N=n, old_C=old_c, old_ACC=old["old_ACC"],
            v1_C=v1_c, delta_v1_minus_old_pp=100*(v1_c-old_c)/n if v1_c is not None else None,
            v1_source_batch=source_batch if v1 else "", v1_rule=ADAPTED if batch in REGION_BATCHES else
            ("明确最终选择 v1" if v1 else ""), source=old["source"],
        ))
    assert sum(x["batch"] == "D4" and x["v1_C"] is not None for x in appendix) == 54
    paired = []
    for p in scoped_csv("paired.csv"):
        target, ref = (meta[p["batch"], p[k]]["configuration"] for k in ("target", "reference"))
        paired.append(dict(p, target_configuration=target, reference_configuration=ref))
    OUT.mkdir(exist_ok=False)
    tables = {
        "summary.csv": summary, "inventory.csv": inv, "missing.csv": missing,
        "old_appendix.csv": appendix, "paired.csv": paired,
    }
    for name, table in tables.items():
        csv_write(OUT / name, table)
    keys = ("N", "C", "W", "U", "ACC", "lower", "upper", "auto_only_C", "delta_native_pp", "delta_loop_pp",
            "native_reference", "loop_reference")
    revised = unique_by(csv_rows(OUT / "summary.csv"), ("batch", "cell"))
    assert revised.keys() == old_summary.keys()
    assert all(tuple(x[k] for k in keys) == tuple(old_summary[key][k] for k in keys)
               for key, x in revised.items())
    original_pairs = scoped_csv("paired.csv")
    assert all(all(actual[k] == v for k, v in old.items())
               for old, actual in zip(original_pairs, csv_rows(OUT / "paired.csv")))
    assert [len(tables[x]) for x in ("summary.csv", "inventory.csv", "missing.csv", "paired.csv")] == [69, 135, 61, 101]
    assert not any(x["batch"] == PHASE14 for table in tables.values() for x in table)
    save(R2 / "configuration_verification_phase11_phase13.json", dict(
        d4_manifest_checked=18, d2048_source_config_checked=18, d3_pilot_checked=18,
        d5_repeats_and_reference_checked=15, d6_checked=12, d8_checked=3,
        d4_appendix_views_joined=54, score_rows_equal=69, paired_rows_equal=101,
        duplicate_config_names_within_batch_prompt=0,
        full_configurations=57, unique_completions=25536, full_batches=8,
        no_gold_or_scoring_rerun=True,
    ))


if __name__ == "__main__":
    main()
