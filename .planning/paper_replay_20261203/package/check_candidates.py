"""Test the runtime's actual conditional-candidate construction on archived IDs.

Uses the frozen tokenizer on CPU and dummy numeric scores. This validates
tokenization and source-format alignment only. No model is constructed.
"""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
os.environ.setdefault("REPLAY_FROZEN", str(REPO / ".planning/phase13_2/sfa_q35_4b_20261123"
                     / "resume_pack4_20261124100059/package"))
from replay import ARMS, candidate_format, event_plan, option_scores


def main():
    data = HERE / "data"
    panel = data / "panel.jsonl"
    rows = [json.loads(line) for line in panel.open()]
    tok = AutoTokenizer.from_pretrained(REPO.parent / "资产/数据/phase13_2/model_metadata",
                                         local_files_only=True)
    dummy = np.zeros(len(tok), dtype=np.float32)
    methods, labels, modes = Counter(), Counter(), Counter()
    unique, full_calls, longest = 0, 0, 0
    errors = []
    for row in rows:
        for name, times in Counter(history for arm, history in ARMS).items():
            s = row["sources"][name]
            plan, _ = event_plan(s["anchor"], row["first_divergence"], name)
            fmt = candidate_format(tok, s["generated_ids"], s["anchor"], row["choice_labels"])
            for j, event_labels in plan.items():
                unique += 1
                try:
                    result = option_scores(tok, fmt, row["input_ids"] + s["generated_ids"][:j], j,
                                dummy, dummy, row["gold"], lambda ids: 0.0)
                except ValueError as e:
                    errors.append(dict(identity=row["identity"], history=name, token_index=j,
                                       labels=event_labels, reason=str(e)))
                    continue
                method = result["method"]
                methods[method] += times
                modes[fmt["mode"]] += times
                for label in event_labels:
                    labels[(row["benchmark"], label, method)] += times
                lengths = [len(v) for v in result["token_ids"].values()]
                longest = max(longest, *lengths)
                if method == "continuation_logprob":
                    full_calls += times * sum(n - 1 for n in lengths)
    report = dict(schema=1, rows=len(rows), replay_paths=len(rows)*len(ARMS),
            tokenization_only=True, dummy_scores=True, unique_source_events=unique,
            path_weighted_event_methods=dict(methods), source_format_modes=dict(modes),
            maximum_candidate_tokens=longest, additional_branch_decode_steps=full_calls,
            label_counts=[dict(benchmark=b, label=l, method=m, count=n)
                          for (b,l,m),n in sorted(labels.items())], errors=errors,
            panel_sha256=hashlib.sha256(panel.read_bytes()).hexdigest(),
            replay_source_sha256=hashlib.sha256((HERE/"replay.py").read_bytes()).hexdigest())
    (data/"candidate_format_audit.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("errors", "label_counts")}))
    if errors:
        raise RuntimeError(f"{len(errors)} candidate encoding errors; see candidate_format_audit.json")


if __name__ == "__main__":
    main()
