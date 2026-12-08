"""Export the four ordered, already-tokenized Phase 13 generation panels.

Read only historical inference inputs. Existing output must match byte for byte.
"""
import argparse
from collections import Counter
import json
from pathlib import Path


ROUND = Path(__file__).resolve().parents[1]
PHASE = ROUND.parent
GPQA = "gpqa_retest_20261104/full/20261104T094719Z_r3/terminal_readback/output/inputs/panel.jsonl"
MMLUPRO = "mmlupro10_20261110/formal1_20261110024825/readback/output/node-0/panel.jsonl"
LOGIQA_BBH = "logiqa_bbh18_20261110/formal1_20261110150825/readback/output/node-0/panel.jsonl"
PANELS = (
    ("GPQA", "gpqa_main", GPQA, 448),
    ("MMLU-Pro", "mmlupro", MMLUPRO, 1203),
    ("LogiQA", "logiqa2", LOGIQA_BBH, 256),
    ("BBH", "bbh", LOGIQA_BBH, 256),
)
HISTORICAL_FIELDS = (
    "identity", "source_index", "source_dataset_index", "question_id", "task",
    "category", "fewshot_sample_ids", "question", "choices", "choice_labels",
    "displayed_choice_indices", "options", "answer_spec", "user_message",
    "prompt", "input_ids",
)
BBH_TASKS = {"logical_deduction_five_objects", "tracking_shuffled_objects_five_objects",
             "boolean_expressions", "date_understanding"}


def encode_line(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


def emit_file(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing panel differs: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(data)


def export_panel(bench, stem, source, count, tokenizer):
    rows = []
    with (PHASE / source).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if source == LOGIQA_BBH and row["benchmark"] != stem:
                continue
            if {"answer", "answer_index", "gold", "gold_letter", "target", "correct", "score"} & row.keys():
                raise ValueError(f"Target-bearing field in {source}")
            if row["prompt"] != "<|im_start|>user\n" + row["user_message"] + "<|im_end|>\n<|im_start|>assistant\n":
                raise ValueError(f"Unexpected rendered prompt for {row['identity']}")
            ids = row["input_ids"]
            if not ids or len(ids) + 8192 > 262144 or not all(type(i) is int and i >= 0 for i in ids):
                raise ValueError(f"Invalid frozen token IDs for {row['identity']}")
            if tokenizer and tokenizer.encode(row["prompt"], add_special_tokens=False).ids != ids:
                raise ValueError(f"Historical tokenizer differs for {row['identity']}")
            if "displayed_choice_indices" in row:
                if row["displayed_choice_indices"] != list(range(len(row["choices"]))):
                    raise ValueError(f"Displayed choice order differs for {row['identity']}")
            result = {key: row[key] for key in HISTORICAL_FIELDS if key in row}
            result.setdefault("question_id", row["identity"])
            result.update(bench=bench, bench_index=len(rows))
            rows.append(result)
    if len(rows) != count or len({r["identity"] for r in rows}) != count:
        raise ValueError(f"Missing or repeated identities in {bench}")
    indices = [r["source_index"] for r in rows]
    if indices != sorted(set(indices)):
        raise ValueError(f"Source order differs in {bench}")
    if bench == "BBH" and Counter(r["task"] for r in rows) != {task: 64 for task in BBH_TASKS}:
        raise ValueError("Incorrect four-task BBH membership")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-json", type=Path, help="also re-encode every rendered prompt")
    args = parser.parse_args()
    tokenizer = None
    if args.tokenizer_json:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
    output = ROUND / "inputs"
    output.mkdir(exist_ok=True)
    for bench, stem, source, count in PANELS:
        rows = export_panel(bench, stem, source, count, tokenizer)
        name = stem + ".jsonl"
        emit_file(output / name, "".join(map(encode_line, rows)).encode("utf-8"))
        lens = [len(r["input_ids"]) for r in rows]
        print(f"{name}: {len(rows)} identities, prompt tokens {min(lens)}..{max(lens)}")


if __name__ == "__main__":
    main()
