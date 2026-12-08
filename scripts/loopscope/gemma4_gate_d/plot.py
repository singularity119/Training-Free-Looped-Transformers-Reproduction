"""CPU-only Gemma 4 E4B Gate D figures from supplied summary statistics."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


BENCHMARKS = {
    "mmlu_pro": "MMLU-Pro · equal-domain macro",
    "bbh": "BBH · equal-task macro",
    "gpqa_main": "GPQA Main · exploratory calibration",
    "logiqa2": "LogiQA2",
    "combined": "Four-benchmark equal-weight macro",
    "macro": "Four-benchmark equal-weight macro",
}


def _decision(record):
    value = record["decision"]
    if value == "SELECTED_WINDOW":
        start = int(record["selected_start"])
        if start not in range(13, 26):
            raise ValueError("E4B selected window is outside the frozen candidate range")
        return f"selected [{start}, {start + 4})"
    return {
        "ABSTAIN_NO_V3_ELIGIBLE": "ABSTAIN: no eligible window",
        "ABSTAIN_COMBINED_RANK_UNSTABLE": "ABSTAIN: rank frequency < 0.80",
    }.get(value, value)


def plot(records, out, full_layers):
    """Write five PNG/PDF 2×2 figures, returning a JSON-ready file manifest.

    Records contain benchmark, position (P0/Panswer), n, expected, point,
    ci_low, ci_high, decision, selected_start. Arrays have shape (2,43),
    entropy first and KL second. Source data are exported by the caller.
    Each benchmark's displayed decision is its own diagnostic selector result;
    only the four-benchmark macro determines the primary window.
    """
    full_layers = set(full_layers)
    if full_layers != set(range(5, 42, 6)):
        raise ValueError("full_layers must match the frozen E4B attention layout")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.7, "legend.frameon": False})
    keyed = {(r["benchmark"], r["position"]): r for r in records}
    if len(keyed) != len(records):
        raise ValueError("Duplicate benchmark/position plot record")
    benchmarks = sorted({r["benchmark"] for r in records})
    if len(benchmarks) != 5:
        raise ValueError("Expected four benchmarks and one combined macro")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for benchmark in benchmarks:
        pair = [keyed[(benchmark, p)] for p in ("P0", "Panswer")]
        fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.2), sharex=True)
        fig.subplots_adjust(left=0.08, right=0.975, bottom=0.25, top=0.85,
                            hspace=0.44, wspace=0.22)
        fig.suptitle(f"Gemma 4 E4B-it  |  {BENCHMARKS.get(benchmark, benchmark)}", y=0.975, fontsize=13)
        fig.text(0.5, 0.932, "Native eager · full-vocabulary trajectories · available coverage",
                 ha="center", fontsize=10, color="#555555")
        for row, record in enumerate(pair):
            for metric in range(2):
                ax = axes[row, metric]
                ax.axvspan(13, 29, facecolor="#ECEAE5", alpha=0.65, zorder=0)
                ax.axvline(24, color="#888888", linestyle=":", linewidth=0.8, zorder=1)
                for layer in range(42):
                    ax.axvspan(layer, layer + 1, ymin=0, ymax=0.025,
                               facecolor="#59616A" if layer in full_layers else "#D9DDE0",
                               edgecolor="white", linewidth=0.2, zorder=3)
                if record.get("point") is None:
                    ax.text(0.5, 0.5, "Not estimable: empty fixed stratum",
                            transform=ax.transAxes, ha="center", fontsize=9)
                else:
                    point = np.asarray(record["point"], dtype=float)
                    low = np.asarray(record["ci_low"], dtype=float)
                    high = np.asarray(record["ci_high"], dtype=float)
                    if any(a.shape != (2, 43) for a in (point, low, high)):
                        raise ValueError("E4B requires H/KL arrays with shape (2,43)")
                    color = ("#477DA4", "#B27D52")[row]
                    ax.fill_between(range(43), low[metric], high[metric], color=color, alpha=0.19, linewidth=0)
                    ax.plot(range(43), point[metric], color=color, linewidth=1.7, zorder=4)
                if record["decision"] == "SELECTED_WINDOW":
                    start = int(record["selected_start"])
                    for boundary in (start, start + 4):
                        ax.axvline(boundary, color="#7F5C9B", linewidth=1.3, zorder=2)
                ax.set_xlim(0, 42)
                ax.set_xticks(range(0, 43, 6))
                ax.set_xlabel("Residual boundary B (0–42)")
                ax.set_ylabel("Entropy H (nats)" if metric == 0 else "KL to final (nats)")
                ax.grid(axis="y", color="#EEEEEE", linewidth=0.6, zorder=0)
                ax.set_title(f"{record['position']} · n={record['n']}/{record['expected']} · {_decision(record)}",
                             loc="left", fontsize=9)
                ax.text(-0.13, 1.10, "abcd"[row * 2 + metric], transform=ax.transAxes,
                        fontweight="bold", fontsize=12)
        for metric in range(2):
            limits = [ax.get_ylim() for ax in axes[:, metric]]
            for ax in axes[:, metric]:
                ax.set_ylim(min(l[0] for l in limits), max(l[1] for l in limits))
        handles = [Patch(facecolor="#ECEAE5", label="Candidate domain B13–B29"),
                   Patch(facecolor="#D9DDE0", label="Sliding attention"),
                   Patch(facecolor="#59616A", label="Full attention"),
                   Line2D([0], [0], color="#7F5C9B", label="Selected window endpoints")]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.145), ncol=4, fontsize=8)
        notes = [
            "Intervals: pointwise 95% percentile bootstrap CI; 2,000 joint within-stratum draws.",
            "Frozen candidates: [s, s+4), s = 13…25 (13 windows); B_s → B_(s+4).",
            "Dotted B24: shared-KV consumers in blocks 24–41; sliding/full KV supplied by blocks 22/23.",
            "Benchmark decisions are diagnostic; the equal-weight macro determines the primary window.",
        ]
        for index, note in enumerate(notes):
            fig.text(0.5, 0.125 - 0.023 * index, note, ha="center", fontsize=8)
        paths = []
        for extension in ("png", "pdf"):
            path = out / f"e4b__{benchmark}.{extension}"
            fig.savefig(path, dpi=220, facecolor="white")
            paths.append(str(path))
        plt.close(fig)
        manifest.append({"benchmark": benchmark, "paths": paths})
    return manifest
