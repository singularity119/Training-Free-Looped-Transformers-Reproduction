from evaluation_worker import validate_record

def verify(record, row, cell, start, index):
    validate_record(record, row, cell, start, index)
    d = record["spectral"]
    if cell["policy"] in ("native", "loop"):
        if d is not None:
            raise ValueError("spectral intervention on a control")
        return
    expected = 1 if cell["policy"] == "fixed_t0" else 2
    if (d["fit_count"], d["decode_refits"], d["fit_error_count"], d["bank_released"],
        d["direction_estimator"], d["k"], d["m"], d["strength"], d["direction_policy"]) != (
        expected, 0, 0, True, "sfa_power", 2, cell["m"], cell["strength"], cell["policy"]):
        raise ValueError("unexpected SFA diagnostics")
    for kind, count in (("prefill", 1), ("decode", len(record["generated_ids"]) - 1)):
        for t, item in enumerate(d["calls_by_kind_and_t"][kind]):
            if (item["t"], item["callbacks"], item["uses"]) != (t, count, count if expected == 2 or t == 1 else 0):
                raise ValueError("unexpected intervention schedule")
        if len(d["calls_by_kind_and_t"][kind]) != 2:
            raise ValueError("missing intervention step")

