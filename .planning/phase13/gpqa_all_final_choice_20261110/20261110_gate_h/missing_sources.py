"""Project existing run pointers without trying to access HPC."""
from catalog import HISTORY, HPC, P11
from prepare import HERE, read, write


def pointers():
    path = HISTORY / "D-2048-S0.json"
    for cell, shards in read(path)["closure"]["raw_roots"].items():
        for item in shards:
            yield dict(batch="D/2048", cell=cell, source=str(path),
                       raw_path=item["run_root"] + "/records.jsonl", indices=item["indices"])
    path = P11 / "gate_d3_pilot98_compressed_closure.json"
    for item in read(path)["attempts"]:
        yield dict(batch="D3 pilot", source=str(path),
                   raw_path=item["run_root"] + "/records.jsonl", count=item["count"])
    for repeat in (1, 2):
        yield dict(batch=f"D5 repeat{repeat}", source=str(HISTORY / "D5-GPQA-only.json"),
                   closure=HPC + "artifacts/phase11-gate-d5-20261014T031414Z/closure-attempt1/closure.json",
                   scope=f"GPQA Main only, repeat={repeat}")
    for batch, name in (("D6", "D6-fresh12.json"), ("D8", "D8-original-thinking.json")):
        path = HISTORY / name
        yield dict(batch=batch, source=str(path), closure=read(path)["source_closure"])


if __name__ == "__main__":
    write(HERE / "missing_source_pointers.jsonl", pointers())
