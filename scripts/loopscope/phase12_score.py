#!/usr/bin/env python3
"""Blind extraction, then an independently invoked sealed-panel scoring step."""
import argparse
import json
from pathlib import Path

from tflt.loopscope.phase12_data import read_jsonl
from tflt.loopscope.phase12_scoring import extract, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("extract", "score"):
        child = sub.add_parser(command)
        child.add_argument("--inputs", required=True)
        child.add_argument("--output", required=True)
        if command == "extract":
            child.add_argument("--raw", required=True)
        else:
            child.add_argument("--extracted", help="Synthetic records only; formal records come from their seals")
            child.add_argument("--gold", required=True)
            authority = child.add_mutually_exclusive_group(required=True)
            authority.add_argument("--sealed-manifest")
            authority.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    input_path = Path(args.inputs)
    if input_path.is_dir():
        from tflt.loopscope.phase12_pipeline import load_inputs
        input_rows = load_inputs(input_path)
    else:
        input_rows = read_jsonl(input_path)
    inputs = {r["identity"]: r for r in input_rows}
    if len(inputs) != len(input_rows):
        raise ValueError("duplicate input identity")
    if args.command == "score":
        if not args.synthetic:
            from tflt.loopscope.phase12_pipeline import validate_phase_seal
            if args.extracted:
                raise ValueError("formal scoring reads sealed records directly, without --extracted")
            manifest_path = Path(args.sealed_manifest)
            manifest = validate_phase_seal(manifest_path)
            records = []
            for filename in manifest["benchmark_seals"]:
                benchmark_path = manifest_path.parent / filename
                benchmark = json.loads(benchmark_path.read_text())
                records.extend(read_jsonl(benchmark_path.parent / benchmark["sealed_records"]))
            if {r["identity"] for r in records} != set(inputs):
                raise ValueError("sealed identity membership differs from inputs")
        else:
            if not args.extracted or not all(r.get("engineering_synthetic") is True for r in input_rows):
                raise ValueError("synthetic scoring requires artificial inputs and --extracted")
            records = read_jsonl(args.extracted)
        # Gold is never opened in the blind-extraction command or acquisition worker.
        gold_rows = read_jsonl(args.gold)
        gold = {r["identity"]: r["target"] for r in gold_rows}
        if len(gold) != len(gold_rows) or set(gold) != set(inputs):
            raise ValueError("gold identities must match complete input membership exactly")
    else:
        records = read_jsonl(args.raw)
    output = []
    for record in records:
        row = inputs[record["identity"]]
        if args.command == "extract":
            raw = record["raw_completion"]
            extraction = (extract(row, raw) if raw is not None else
                          {"extraction_status": "engineering_failure", "kind": None, "value": None})
            output.append({**record, "extraction": extraction})
        else:
            output.append({**record, "score": score(record["extraction"], gold[record["identity"]], row)})
    # Exclusive creation keeps extraction and scored artifacts separate and preserves reruns.
    with Path(args.output).open("x") as stream:
        for record in output:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({"command": args.command, "records": len(output), "output": args.output}))


if __name__ == "__main__":
    main()
