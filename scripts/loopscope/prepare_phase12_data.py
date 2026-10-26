#!/usr/bin/env python3
"""Normalize previously downloaded fixed official sources or verify OSS readback."""
import argparse
import json
from tflt.loopscope.phase12_data import prepare, verify_package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("prepare")
    build.add_argument("--source-root", required=True)
    build.add_argument("--output-root", required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--package-root", required=True)
    verify.add_argument("--reference-root")
    args = parser.parse_args()
    if args.command == "prepare":
        metadata, report = prepare(args.source_root, args.output_root)
        print(json.dumps({"tasks": metadata["tasks"], "report": report}, indent=2))
    else:
        print(json.dumps(verify_package(args.package_root, args.reference_root), indent=2))


if __name__ == "__main__":
    main()
