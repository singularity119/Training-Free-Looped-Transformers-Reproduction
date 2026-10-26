#!/usr/bin/env python3
"""CPU-only Phase 12 tokenizer validation, rank routing and acquisition sealing."""
import argparse
import json
from pathlib import Path

from tflt.loopscope.phase12_pipeline import (load_inputs, shard_summary, validate_tokenizer,
                                           merge_and_seal, close_phase, write_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    tokenize = sub.add_parser("tokenizer")
    tokenize.add_argument("--tokenizer-path", required=True)
    tokenize.add_argument("--tokenizer-source", required=True)
    shard = sub.add_parser("shards")
    shard.add_argument("--world-size", type=int, default=16)
    seal = sub.add_parser("seal")
    seal.add_argument("--records", nargs="+", required=True)
    seal.add_argument("--benchmark", choices=("logiqa2", "math500", "bbh"))
    close = sub.add_parser("close-phase")
    close.add_argument("--benchmark-seals", nargs=3, required=True)
    close.add_argument("--output", required=True)
    close.add_argument("--synthetic", action="store_true")
    for command in (tokenize, shard, seal):
        command.add_argument("--inference-dir", required=True)
        command.add_argument("--output", required=True)
        command.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    if args.command == "close-phase":
        print(json.dumps(close_phase(args.benchmark_seals, args.output, formal=not args.synthetic), indent=2))
        return
    rows = load_inputs(args.inference_dir, formal=not args.synthetic)
    if args.command == "tokenizer":
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True, trust_remote_code=False)
        result = validate_tokenizer(rows, tokenizer, tokenizer_source=args.tokenizer_source)
        write_json(args.output, result)
    elif args.command == "shards":
        result = shard_summary(rows, args.world_size)
        write_json(args.output, result)
    else:
        result = merge_and_seal(rows, args.records, args.output, formal=not args.synthetic, benchmark=args.benchmark)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
