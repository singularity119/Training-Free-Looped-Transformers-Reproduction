"""Gate E freeze, blind extraction, seal, then separately authorized scoring."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from tflt.loopscope.phase13_2.evaluation_contract import build_manifest, read_panel
from tflt.loopscope.phase13_2.evaluation_scoring import (
    prepare_predictions, resolve_reviews, score_sealed, write_score_tables)


def readjl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")


def writejl(path, values):
    with Path(path).open("x") as f:
        for value in values:
            f.write(json.dumps(value, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["freeze", "extract", "seal", "score"])
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--window", choices=["w15_19", "w13_17"])
    parser.add_argument("--records", type=Path, help="JSONL concatenation of successful raw records")
    parser.add_argument("--decisions", type=Path, help="JSON object keyed by anonymous review_id")
    parser.add_argument("--gold", type=Path, help="Explicit identity-to-label JSON mapping; score mode only")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "freeze":
        manifest = build_manifest(args.repo.resolve())
        write_json(args.output / "manifest.json", manifest)
        writejl(args.output / "formal.jsonl", read_panel(manifest["panel"]))
        return
    if not args.manifest or not args.window:
        parser.error("manifest and window required")
    manifest = json.loads(args.manifest.read_text())
    window = next(w for w in manifest["windows"] if w["name"] == args.window)
    if args.mode == "extract":
        if not args.records:
            parser.error("records required")
        predictions, reviews = prepare_predictions(readjl(args.records), read_panel(manifest["panel"]), window["configurations"])
        writejl(args.output / "predictions_pending.jsonl", predictions)
        writejl(args.output / "anonymous_review.jsonl", reviews)
    elif args.mode == "seal":
        predictions = readjl(args.output / "predictions_pending.jsonl")
        reviews = readjl(args.output / "anonymous_review.jsonl")
        decisions = json.loads(args.decisions.read_text()) if args.decisions else {}
        resolved = resolve_reviews(predictions, reviews, decisions)
        if len(resolved) != window["total_pairs"]:
            raise ValueError("window count differs")
        writejl(args.output / "predictions_sealed.jsonl", resolved)
        write_json(args.output / "seal.json", dict(window=args.window, rows=len(resolved),
                   gold_read=False, semantic_reviews=len(reviews),
                   sealed_at=datetime.now(timezone.utc).isoformat(),
                   prediction_file="predictions_sealed.jsonl", manifest=str(args.manifest)))
    else:
        if not args.gold:
            parser.error("explicit gold mapping required after seal")
        seal = json.loads((args.output / "seal.json").read_text())
        predictions = readjl(args.output / seal["prediction_file"])
        if seal["window"] != args.window or seal["rows"] != window["total_pairs"] or len(predictions) != seal["rows"]:
            raise ValueError("seal closure differs")
        # This is the first gold read in this pipeline.
        gold = json.loads(args.gold.read_text())
        rows, summaries = score_sealed(predictions, gold, window["configurations"])
        write_score_tables(args.output / "scores", rows, summaries)


if __name__ == "__main__":
    main()
