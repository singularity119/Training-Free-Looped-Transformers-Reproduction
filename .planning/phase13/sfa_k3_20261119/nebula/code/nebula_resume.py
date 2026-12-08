"""Resume stable packed ranks across Nebula preemption, retaining every attempt."""
import json
import os
from pathlib import Path
import time


def output_name(node, generation):
    return "output" if generation == 0 else f"output-g{generation}-node{node}"


def claim_generation(root, node, deadline):
    first = root / "output"
    if node == 0:
        first.mkdir(exist_ok=True)
    else:
        while not first.is_dir():
            if time.monotonic() >= deadline:
                raise TimeoutError("initial shared output unavailable")
            time.sleep(.5)
    original_node = first / f"node-{node}"
    try:
        original_node.mkdir()
        generation, output, evidence = 0, first, original_node
    except FileExistsError:
        generation = 1
        while True:
            output = root / output_name(node, generation)
            try:
                output.mkdir()
                break
            except FileExistsError:
                generation += 1
        evidence = output / f"node-{node}"
        evidence.mkdir()
    state = dict(node=node, generation=generation, output_name=output.name)
    content = json.dumps(state) + "\n"
    with (evidence / "generation.json").open("x") as stream:
        stream.write(content)
    pointer = original_node / "active_generation.json"
    tmp = original_node / f".active-generation-{generation}.tmp"
    with tmp.open("x") as stream:
        stream.write(content)
    tmp.replace(pointer)
    return output, evidence, state


def resume_work(root, model_dir, rank, work):
    """Validate a preceding record exactly as at final readback before skipping."""
    generation = int(os.environ["SFA_GENERATION"])
    node = int(os.environ["SFA_NODE"])
    expected = dict(work)
    candidates = []
    for g in range(generation):
        records = root / output_name(node, g) / f"worker-{rank}" / "records"
        try:
            names = list(records.iterdir())
        except FileNotFoundError:
            continue
        candidates.extend(path for path in names if path.suffix == ".json")
    valid, invalid = set(), []
    if candidates:
        from tokenizers import Tokenizer
        from sfa_verify import verify_record
        tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        config = json.loads((model_dir / "tokenizer_config.json").read_text())
        special = set(config["additional_special_tokens"]) | {config["eos_token"], config["pad_token"]}
        excluded = {tokenizer.token_to_id(token) for token in special}
        if None in excluded:
            raise ValueError("model tokenizer lacks a declared special token")
        for path in candidates:
            try:
                index = int(path.stem)
                row, cell = expected[index]
                raw = json.loads(path.read_text())
                if (path.name != f"{index:06d}.json" or raw["work_index"] != index or raw["rank"] != rank or
                        raw["group_id"] != cell["group_id"] or raw["config"] != cell):
                    raise ValueError("prior generation key, rank or recipe mismatch")
                positions = [i for i, token in enumerate(row["input_ids"]) if token not in excluded]
                verify_record(raw, (row, len(positions), positions[-1]),
                              (cell["policy"], cell["m"], cell["strength"]), "formal", tokenizer)
            except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
                invalid.append(dict(path=str(path), reason=str(exc)))
                continue
            if index in valid:
                raise ValueError(f"two valid predecessor records for {index} on rank {rank}")
            valid.add(index)
    remaining = [item for item in work if item[0] not in valid]
    return remaining, dict(generation=generation, rank=rank, assigned_before_resume=len(work),
                           verified_previous=len(valid), assigned=len(remaining), invalid_previous=invalid)
