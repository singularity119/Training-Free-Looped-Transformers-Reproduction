"""Plot frozen Phase 13-2 scalar trajectories without reading model or outcome data.

Figure contract: a quantitative grid compares the two observation positions, with
separate entropy and KL axes. Matching-identity supplements distinguish coverage
composition from position and implementation differences. Intervals are pointwise
percentile bootstrap intervals, not simultaneous selector confidence bounds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


GROUPS = ("native_eager", "fused_eager", "native_sdpa", "fused_sdpa")
POSITIONS = ("P0", "Panswer")
COLORS = {"native_eager": "#477DA4", "fused_eager": "#B27D52",
          "native_sdpa": "#477DA4", "fused_sdpa": "#B27D52"}
BENCH_NAMES = {"mmlu_pro": "MMLU-Pro · 14-domain macro", "bbh": "BBH · 4-task macro",
               "gpqa_main": "GPQA Main · exploratory", "logiqa2": "LogiQA2",
               "macro": "Four-benchmark equal-weight macro",
               "combined": "Four-benchmark equal-weight macro"}
VIEW_NAMES = {"main": "available coverage", "within_common": "within-group common identities",
              "global_common": "four-group common identities"}


def _style():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                        "pdf.fonttype": 42, "svg.fonttype": "none",
                        "axes.spines.top": False, "axes.spines.right": False,
                        "axes.linewidth": 0.7, "legend.frameon": False})


def _axes_base(ax, metric):
    ax.axvspan(10, 22, color="#ECEAE5", alpha=0.65, zorder=0)
    for block in range(32):
        ax.axvspan(block, block + 1, ymin=0.0, ymax=0.025,
                   facecolor="#59616A" if block % 4 == 3 else "#D9DDE0",
                   edgecolor="white", linewidth=0.3, zorder=3)
    ax.set_xlim(0, 32)
    ax.set_xticks(range(0, 33, 4))
    ax.set_xlabel("Residual boundary B (0–32)")
    ax.set_ylabel("Entropy H (nats)" if metric == 0 else "KL to final (nats)")
    ax.grid(axis="y", color="#EEEEEE", linewidth=0.6, zorder=0)


def _decision(record):
    value = record.get("decision", "UNESTIMABLE")
    if value == "SELECTED_WINDOW":
        start = record["selected_start"]
        return f"selected [{start}, {start + 4})"
    return {"ABSTAIN_NO_V3_ELIGIBLE": "ABSTAIN: no eligible window",
            "ABSTAIN_COMBINED_RANK_UNSTABLE": "ABSTAIN: rank frequency < 0.80"}.get(value, value)


def _draw(ax, record, metric, *, label=None, alpha=0.18):
    if record.get("point") is None:
        ax.text(0.5, 0.5, "Not estimable: empty fixed stratum", ha="center",
                transform=ax.transAxes, fontsize=9)
        return
    point = np.asarray(record["point"], dtype=float)
    low, high = np.asarray(record["ci_low"]), np.asarray(record["ci_high"])
    if point.shape != (2, 33) or low.shape != point.shape or high.shape != point.shape:
        raise ValueError("Expected point and interval arrays with shape (2, 33)")
    group = record["group"]
    color = COLORS[group]
    linestyle = "--" if group.endswith("sdpa") else "-"
    ax.fill_between(range(33), low[metric], high[metric], color=color, alpha=alpha, linewidth=0)
    ax.plot(range(33), point[metric], color=color, linestyle=linestyle,
            linewidth=1.6, label=label, zorder=4)


def _save(fig, directory, stem):
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in ("png", "pdf"):
        path = directory / f"{stem}.{extension}"
        fig.savefig(path, dpi=220, facecolor="white")
        paths.append(str(path))
    plt.close(fig)
    return paths


def _footer(fig, *, overlay=False):
    handles = [Patch(facecolor="#ECEAE5", label="Candidate domain B10–B22"),
               Patch(facecolor="#D9DDE0", label="Linear attention block"),
               Patch(facecolor="#59616A", label="Full attention block")]
    if not overlay:
        handles.append(Line2D([0], [0], color="#7F5C9B", linewidth=2, label="Selected window endpoints"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.075),
               ncol=len(handles), fontsize=8)
    fig.text(0.5, 0.047, "Shading: pointwise 95% percentile bootstrap CI (2,000 joint within-stratum draws).",
             ha="center", fontsize=8)
    fig.text(0.5, 0.026, "Candidates: [s, s+4), s = 10…18; B_s → B_(s+4). Each contains 3 linear + 1 full block.",
             ha="center", fontsize=8)


def plot_all(records, output_dir):
    """Render records supplied by the CPU analysis; return a JSON-ready manifest.

    Each record has group, view, position, benchmark, n, expected, point, ci_low,
    ci_high, decision and selected_start. Curves have shape (2, 33), H then KL.
    The parent analysis writes the source data and validates paired membership.
    """
    _style()
    output_dir = Path(output_dir)
    keyed = {(r["group"], r["view"], r["position"], r["benchmark"]): r for r in records}
    if len(keyed) != len(records):
        raise ValueError("Duplicate plot record")
    manifest = []
    combinations = sorted({(r["group"], r["view"], r["benchmark"]) for r in records})
    for group, view, benchmark in combinations:
        pair = [keyed[(group, view, position, benchmark)] for position in POSITIONS]
        fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4), sharex=True)
        fig.subplots_adjust(left=0.075, right=0.975, bottom=0.21, top=0.84, hspace=0.45, wspace=0.22)
        fig.suptitle(f"{group.replace('_', ' / ')}  |  {BENCH_NAMES.get(benchmark, benchmark)}", y=0.97, fontsize=13)
        fig.text(0.5, 0.925, VIEW_NAMES.get(view, view), ha="center", fontsize=10, color="#555555")
        for row, record in enumerate(pair):
            for metric in range(2):
                ax = axes[row, metric]
                _axes_base(ax, metric)
                _draw(ax, record, metric)
                if record.get("decision") == "SELECTED_WINDOW":
                    start = record["selected_start"]
                    for boundary in (start, start + 4):
                        ax.axvline(boundary, color="#7F5C9B", linewidth=1.3, alpha=0.85, zorder=2)
                ax.set_title(f"{POSITIONS[row]} · n={record['n']}/{record['expected']} · {_decision(record)}",
                             loc="left", fontsize=9)
                ax.text(-0.12, 1.11, "abcd"[row * 2 + metric], transform=ax.transAxes,
                        fontweight="bold", fontsize=12)
        # Identical units and y-range for the two positions make magnitude comparisons honest.
        for metric in range(2):
            limits = [ax.get_ylim() for ax in axes[:, metric]]
            for ax in axes[:, metric]:
                ax.set_ylim(min(x[0] for x in limits), max(x[1] for x in limits))
        _footer(fig)
        paths = _save(fig, output_dir / view, f"{group}__{benchmark}")
        manifest.append({"kind": "main" if view == "main" else "supplement", "group": group,
                         "view": view, "benchmark": benchmark, "paths": paths})

    common_benches = sorted({r["benchmark"] for r in records if r["view"] == "global_common"})
    for benchmark in common_benches:
        fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4), sharex=True)
        fig.subplots_adjust(left=0.075, right=0.975, bottom=0.21, top=0.81, hspace=0.42, wspace=0.22)
        fig.suptitle(f"Four-group paired view  |  {BENCH_NAMES.get(benchmark, benchmark)}", y=0.97, fontsize=13)
        for row, position in enumerate(POSITIONS):
            group_records = [keyed[(g, "global_common", position, benchmark)] for g in GROUPS]
            counts = {(r["n"], r["expected"]) for r in group_records}
            if len(counts) != 1:
                raise ValueError("Global common view must have identical coverage across groups")
            n, expected = next(iter(counts))
            for metric in range(2):
                ax = axes[row, metric]
                _axes_base(ax, metric)
                for record in group_records:
                    _draw(ax, record, metric, label=record["group"].replace("_", " / "), alpha=0.08)
                ax.set_title(f"{position} · matched n={n}/{expected}", loc="left", fontsize=10)
                ax.text(-0.12, 1.11, "abcd"[row * 2 + metric], transform=ax.transAxes,
                        fontweight="bold", fontsize=12)
        for metric in range(2):
            limits = [ax.get_ylim() for ax in axes[:, metric]]
            for ax in axes[:, metric]:
                ax.set_ylim(min(x[0] for x in limits), max(x[1] for x in limits))
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.927), ncol=4, fontsize=9)
        _footer(fig, overlay=True)
        paths = _save(fig, output_dir / "paired_overlay", benchmark)
        manifest.append({"kind": "paired_overlay", "view": "global_common", "benchmark": benchmark, "paths": paths})
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.source.read_text())
    result = plot_all(payload["records"] if isinstance(payload, dict) else payload, args.output)
    print(json.dumps(result, indent=2))
