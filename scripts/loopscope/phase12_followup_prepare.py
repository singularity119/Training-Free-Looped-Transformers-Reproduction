#!/usr/bin/env python3
"""Assemble five fixed source-adapter products, or verify a complete OSS reread."""
import argparse
import json
from tflt.loopscope.phase12_followup_data import assemble, verify_package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("assemble")
    build.add_argument("--source-root", required=True)
    build.add_argument("--output-root", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--package-root", required=True)
    verify.add_argument("--reference-root")
    args = parser.parse_args()
    if args.command == "assemble":
        metadata, _ = assemble(args.source_root, args.output_root)
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(verify_package(args.package_root, args.reference_root), indent=2))


if __name__ == "__main__":
    main()
