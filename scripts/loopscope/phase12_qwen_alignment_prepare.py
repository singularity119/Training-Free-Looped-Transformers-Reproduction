#!/usr/bin/env python3
"""Prepare an incremental Qwen-report alignment revision; no model or score access."""
import argparse
import json
from tflt.loopscope.phase12_qwen_alignment import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--proposal", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.old_root, args.output_root, args.proposal), indent=2))


if __name__ == "__main__":
    main()
