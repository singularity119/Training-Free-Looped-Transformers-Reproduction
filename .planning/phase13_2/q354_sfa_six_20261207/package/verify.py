from evaluation_worker import validate_record

def verify(record, row, cell, start, index):
    validate_record(record, row, cell, start, index)
    d = record["spectral"]
    expected = 1 if cell["policy"] == "fixed_t0" else cell["k"]
    if (d["fit_count"], d["decode_refits"], d["fit_error_count"], d["bank_released"],
        d["direction_estimator"], d["k"], d["m"], d["strength"], d["direction_policy"]) != (
        expected, 0, 0, True, "sfa_power", cell["k"], cell["m"], cell["strength"], cell["policy"]):
        raise ValueError("unexpected SFA diagnostics")
    for kind, count in (("prefill", 1), ("decode", len(record["generated_ids"]) - 1)):
        for t, item in enumerate(d["calls_by_kind_and_t"][kind]):
            if (item["t"], item["callbacks"], item["uses"]) != (t, count, count if cell["policy"] == "current_t" or t > 0 else 0):
                raise ValueError("unexpected intervention schedule")
        if len(d["calls_by_kind_and_t"][kind]) != cell["k"]:
            raise ValueError("missing intervention step")

