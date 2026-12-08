"""Check a canary or full forced-replay bundle, then produce descriptive source data and figures."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


PATHS = (("native", "native"), ("k2", "k2"), ("sfa", "k2"), ("sfa", "sfa"), ("k2", "sfa"))
HISTORIES = ("native", "k2", "sfa")
STAGES = ("entry", "native_exit", "after_t0", "after_t1")
RESIDUALS = ("residual_before_t0", "residual_after_t0", "residual_before_t1", "residual_after_t1")
LANDMARKS = ("P0", "fork", "Pans-8", "Pans-4", "Pans-1", "Pans")
STRATA = ("gain", "loss", "both_correct", "both_noncorrect")
BASE = ("panel_index", "identity", "benchmark", "stratum", "arm", "history", "gold",
        "native_outcome", "k2_outcome", "sfa_outcome", "consumed", "prediction_position", "target_position")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_table(directory, name, rows, fields):
    with (directory / (name + ".csv")).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def positions(panel, history):
    result = {"P0": 0}
    fork = panel["first_divergence"]
    if history != "native" and fork["token_index"] is not None and fork["status"] == "diverged":
        result["fork"] = fork["token_index"]
    anchor = panel["sources"][history]["anchor"]
    if anchor["status"] == "ok":
        for offset in (0, 1, 4, 8):
            consumed = anchor["token_index"] - offset
            if consumed >= 0:
                result["Pans" if offset == 0 else f"Pans-{offset}"] = consumed
    return result


def read_options(event, panel):
    options = event["options"]
    if options is None:
        require(event.get("options_reason"), "missing options without an explanation")
        return None
    labels = set(panel["choice_labels"])
    require(set(options["scores"]) == set(options["token_ids"]) == labels, "incomplete option set")
    gold = panel["gold"]
    require(gold in labels and len(labels) >= 2, "invalid gold choice for ordered options")
    scores = options["scores"]
    require(all(np.isfinite(list(scores.values()))), "non-finite option score")
    ids = list(options["token_ids"].values())
    require(all(isinstance(seq, list) and seq for seq in ids), "empty candidate continuation")
    distinct = {tuple(seq) for seq in ids}
    require(len(distinct) == len(labels), "candidate tokenizations are indistinguishable")
    require(options["method"] in {"single_token_logprob", "continuation_logprob"}, "unknown scoring method")
    if options["method"] == "single_token_logprob":
        require(all(len(seq) == 1 for seq in ids), "multi-token option scored as a single token")
    best_wrong = max(score for label, score in scores.items() if label != gold)
    require(np.isclose(options["margin"], scores[gold] - best_wrong, rtol=1e-6, atol=1e-6),
            "reported margin differs from gold minus strongest wrong")
    return options


def original_geometry(before, after):
    """Both vectors are local to one update on one history and one input state."""
    before = before.astype(np.float64)
    after = after.astype(np.float64)
    n0, n1 = np.linalg.norm(before), np.linalg.norm(after)
    valid = n0 > 0 and n1 > 0
    angle = None
    if valid:
        cosine = np.clip(np.dot(before, after) / (n0 * n1), -1, 1)
        angle = float(np.degrees(np.arccos(cosine)))
    return dict(before_norm=n0, after_norm=n1, norm_change=n1 - n0,
                norm_ratio=n1 / n0 if n0 else None, difference_norm=np.linalg.norm(after - before),
                angle_degrees=angle)


def local_updates(arm, vectors):
    yield "first_window_traversal", original_geometry(vectors["entry"], vectors["native_exit"])
    if arm == "native":
        return
    for step, initial in enumerate(("entry", "after_t0")):
        yield f"accepted_state_t{step}", original_geometry(vectors[initial], vectors[f"after_t{step}"])
        if arm == "sfa":
            yield f"residual_edit_t{step}", original_geometry(
                vectors[f"residual_before_t{step}"], vectors[f"residual_after_t{step}"])


def canonical_prefix(sources, history, consumed):
    observed = sources[history]["generated_ids"][:consumed]
    return next(name for name in HISTORIES if
                sources[name]["generated_ids"][:consumed] == observed and
                len(sources[name]["generated_ids"]) >= consumed)


def collect(panel, root, check_only):
    state_rows, state_vectors, geometry, landmarks, option_rows, coverage = [], [], [], [], [], []
    vector_indices, width = {}, None
    for item in panel:
        sources = item["sources"]
        common = {key: item[key] for key in ("panel_index", "identity", "benchmark", "stratum", "gold")}
        common.update({name + "_outcome": sources[name]["outcome"] for name in HISTORIES})
        qdir = root / "records" / f"{item['panel_index']:03d}"
        expected = {arm + "__" + history for arm, history in PATHS}
        require({p.stem for p in qdir.glob("*__*.json")} == expected, f"incorrect JSON path coverage: {qdir}")
        require({p.stem for p in qdir.glob("*.npz")} == expected, f"incorrect NPZ path coverage: {qdir}")
        for arm, history in PATHS:
            record_path = qdir / f"{arm}__{history}.json"
            record = json.loads(record_path.read_text())
            for key in ("panel_index", "identity", "benchmark", "gold"):
                require(record[key] == common[key], f"mismatched {key}: {record_path}")
            require((record["arm"], record["history"]) == (arm, history), f"path mismatch: {record_path}")
            require(record["historical_status"] == sources[history]["outcome"], f"score mismatch: {record_path}")
            require(record["input_ids"] == item["input_ids"] and record["generated_ids"] == sources[history]["generated_ids"]
                    and record["choice_labels"] == item["choice_labels"], f"input or option order changed: {record_path}")
            require(record["prefill_count"] == 1 and record["decode_count"] == len(record["generated_ids"]) - 1,
                    f"incomplete archived token replay: {record_path}")
            expected_positions = positions(item, history)
            seen, seen_consumed, used = {}, set(), set()
            stages = STAGES[:2] if arm == "native" else STAGES
            with np.load(record_path.with_suffix(".npz"), allow_pickle=False) as archive:
                for event in record["events"]:
                    consumed = event["consumed"]
                    position = len(item["input_ids"]) + consumed - 1
                    require(0 <= consumed < len(sources[history]["generated_ids"]), "history bounds")
                    require(position == event["prediction_position"], "prediction position off by one")
                    target = event["target_position"]
                    require(0 <= target <= position and (consumed == 0 or target == position), "invalid edited row")
                    require(event["virtual_updates"] == (0 if arm == "native" else 2)
                            and event["extra_cache_stash_traversals"] == (0 if arm == "native" else 1),
                            "cache commitment / update count mismatch")
                    forced = sources[history]["generated_ids"][consumed]
                    fed = item["input_ids"][-1] if consumed == 0 else sources[history]["generated_ids"][consumed - 1]
                    target_id = item["input_ids"][target] if consumed == 0 else fed
                    require((event["forced_next_id"], event["prediction_input_token_id"], event["target_token_id"])
                            == (forced, fed, target_id), "recorded history or intervention token identity mismatch")
                    require(consumed not in seen_consumed, "multiple events for same consumed prefix")
                    seen_consumed.add(consumed)
                    labels = event["labels"]
                    require(bool(labels) and all(x not in seen for x in labels) and len(set(labels)) == len(labels),
                            "duplicate or empty landmark labels")
                    seen.update({label: consumed for label in labels})
                    names = event["vectors"]
                    require(set(names) == set(stages + (RESIDUALS if arm == "sfa" else ())), "missing state vector")
                    require(not (used & set(names.values())) and len(set(names.values())) == len(names),
                            "reused vector key across observed states")
                    used.update(names.values())
                    vectors = {name: archive[key] for name, key in names.items()}
                    for vec in vectors.values():
                        require(vec.ndim == 1 and vec.size >= 2 and vec.dtype.kind == "f" and np.isfinite(vec).all(),
                                f"invalid residual-stream vector: {record_path}")
                        width = vec.size if width is None else width
                        require(width == vec.size, "hidden width changed across replay paths")
                    metadata = dict(common, arm=arm, history=history, consumed=consumed,
                                    prediction_position=position, target_position=target)
                    options = read_options(event, item)
                    for label in labels:
                        landmarks.append(dict(metadata, label=label, options=options,
                                              options_reason=event.get("options_reason", ""),
                                              fork_logprobs=event.get("fork_logprobs")))
                    if check_only:
                        continue
                    shared_history = canonical_prefix(sources, history, consumed)
                    for stage in stages:
                        key = (item["panel_index"], arm, consumed, shared_history, target, stage)
                        if key not in vector_indices:
                            vector_indices[key] = len(state_vectors)
                            state_vectors.append(vectors[stage].astype(np.float32))
                        index = vector_indices[key]
                        reference_index = index
                        repeat_error = 0.0
                        if not np.array_equal(vectors[stage], state_vectors[index]):
                            repeat_error = float(np.linalg.norm(vectors[stage].astype(np.float64) - state_vectors[index]))
                            index = len(state_vectors)
                            state_vectors.append(vectors[stage].astype(np.float32))
                        state_rows.extend(dict(metadata, label=label, stage=stage, vector_index=index,
                                               reference_index=reference_index, repeat_difference_norm=repeat_error)
                                          for label in labels)
                    for update, stats in local_updates(arm, vectors):
                        geometry.extend(dict(metadata, label=label, update=update, **stats) for label in labels)
                    if options is not None:
                        for label in labels:
                            for letter, tokens in options["token_ids"].items():
                                option_rows.append(dict(metadata, label=label, choice=letter, token_ids=json.dumps(tokens),
                                    surface=options.get("surfaces", {}).get(letter, ""), score=options["scores"][letter],
                                    method=options["method"], margin=options["margin"]))
                require(set(archive.files) == used, f"unexpected NPZ member: {record_path}")
            require(seen == expected_positions, f"landmark coverage: {record_path} {seen} vs {expected_positions}")
            for label in LANDMARKS:
                anchor = sources[history]["anchor"]
                if label == "fork":
                    reason = "native_history" if history == "native" else item["first_divergence"]["status"]
                elif anchor["status"] == "ok":
                    reason = "offset_before_generated_history"
                else:
                    reason = anchor["status"]
                coverage.append(dict(common, arm=arm, history=history, label=label, present=int(label in seen),
                                     missing_reason="" if label in seen else reason,
                                     anchor_status=anchor["status"], truncated=sources[history]["truncated"],
                                     fork_status=item["first_divergence"]["status"]))
    return state_vectors, state_rows, geometry, landmarks, option_rows, coverage


def paired_margins(landmarks):
    pairs = []
    matched = defaultdict(dict)
    for row in landmarks:
        if row["history"] != "native":
            matched[(row["panel_index"], row["history"], row["label"])][row["arm"]] = row
    for rows in matched.values():
        k2, sfa = rows["k2"], rows["sfa"]
        require(k2["consumed"] == sfa["consumed"] and k2["target_position"] == sfa["target_position"],
                "paired readouts observed different token positions")
        a, b = k2["options"], sfa["options"]
        entry = {key: k2[key] for key in BASE if key != "arm"}
        entry["label"] = k2["label"]
        if a is None or b is None:
            entry.update(reason=f"k2={k2['options_reason']}|sfa={sfa['options_reason']}")
        else:
            require(all(a.get(key) == b.get(key) for key in ("method", "token_ids", "surfaces")),
                    "same-history paired readouts used incompatible candidate continuations")
            delta = b["margin"] - a["margin"]
            entry.update(method=a["method"], k2_margin=a["margin"], sfa_margin=b["margin"], delta=delta,
                         sign="up" if delta > 0 else "down" if delta < 0 else "tie")
        pairs.append(entry)
    return pairs


def fork_preferences(landmarks, panel):
    """Use the K2-source paths once at their last shared prefix; all four paths are archived."""
    originals = {r["panel_index"]: r for r in panel}
    pairs = defaultdict(dict)
    for row in landmarks:
        if row["label"] == "fork" and row["history"] == "k2":
            pairs[row["panel_index"]][row["arm"]] = row
    output = []
    for index, arms in pairs.items():
        row, spectral = arms["k2"], arms["sfa"]
        j = row["consumed"]
        sources = originals[index]["sources"]
        k2, sfa = (sources[h]["generated_ids"] for h in ("k2", "sfa"))
        require(k2[:j] == sfa[:j] and k2[j] != sfa[j] and j == spectral["consumed"],
                "divergence input prefixes or competing token IDs do not align")
        data = {k:row[k] for k in BASE if k not in ("arm", "history")}
        data.update(k2_token_id=k2[j], sfa_token_id=sfa[j])
        for arm, rec in arms.items():
            logprob = rec["fork_logprobs"]
            require(logprob and set(logprob) == {"k2", "sfa"} and np.isfinite(list(logprob.values())).all(),
                    "missing logprobs of the two observed tokens at divergence")
            data[arm + "_sfa_token_minus_k2_token"] = logprob["sfa"] - logprob["k2"]
        data["preference_shift"] = data["sfa_sfa_token_minus_k2_token"] - data["k2_sfa_token_minus_k2_token"]
        output.append(data)
    return output


def summarize_pairs(pairs):
    groups = defaultdict(list)
    dims = ("benchmark", "stratum", "history", "label", "method")
    for row in pairs:
        if "delta" in row:
            groups[tuple(row[d] for d in dims)].append(row)
    summary = []
    for group, rows in sorted(groups.items()):
        values = [row["delta"] for row in rows]
        q25, median, q75 = np.percentile(values, [25, 50, 75])
        signs = Counter(row["sign"] for row in rows)
        summary.append(dict(zip(dims, group), n=len(rows), up=signs["up"], tie=signs["tie"], down=signs["down"],
                            mean=float(np.mean(values)), q25=q25, median=median, q75=q75))
    return summary


def shared_pca(vectors, rows, output):
    from scipy.sparse.linalg import svds
    points = np.stack(vectors)
    basis_indices = np.array(sorted({r["reference_index"] for r in rows}))
    if len(points) == len(basis_indices):
        centers = points
    else:
        centers = points[basis_indices]
    mean = centers.mean(axis=0, dtype=np.float64).astype(np.float32)
    centers -= mean
    total_ss = np.einsum("ij,ij->", centers, centers, dtype=np.float64)
    require(len(centers) >= 2 and total_ss > 0, "insufficient variation for two-dimensional PCA")
    if min(centers.shape) <= 32:
        _, singular, axes = np.linalg.svd(centers, full_matrices=False)
        singular, axes = singular[:2], axes[:2]
    else:
        start = np.random.default_rng(20261203).standard_normal(min(centers.shape)).astype(np.float32)
        _, singular, axes = svds(centers, k=2, which="LM", v0=start, tol=1e-6)
        order = np.argsort(-singular)
        singular, axes = singular[order], axes[order]
    for axis in axes:
        if axis[np.argmax(np.abs(axis))] < 0:
            axis *= -1
    if centers is not points:
        points -= mean
    coordinates = points @ axes.T
    variance = singular.astype(np.float64)**2 / total_ss
    np.savez(output / "shared_pca_basis.npz", mean=mean, components=axes,
             explained_variance_ratio=variance, fitted_vector_count=len(centers))
    for row in rows:
        row["pc1"], row["pc2"] = coordinates[row["vector_index"]].tolist()
    return variance, len(centers)


def save_figure(fig, path):
    for suffix in ("pdf", "png"):
        fig.savefig(path.with_suffix("." + suffix), dpi=225, bbox_inches="tight", facecolor="white")


def draw_figures(states, pairs, geometry, variance, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "sans-serif", "pdf.fonttype": 42, "svg.fonttype": "none",
                         "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "axes.labelcolor": "#26323c"})
    colors = {"native": "#596772", "k2": "#32779c", "sfa": "#b45439"}
    methods = {"native": "Native", "k2": "K2", "sfa": "SFA"}
    benchmarks = sorted({row["benchmark"] for row in states})
    all_stages = {"native": ("entry", "native_exit"), "k2": ("entry", "after_t0", "after_t1"),
                  "sfa": ("entry", "after_t0", "after_t1")}
    labels = ("P0", "fork", "Pans")
    shown = [r for r in states if r["stage"] in all_stages[r["arm"]]]
    limits = {}
    for coord in ("pc1", "pc2"):
        low = min(r[coord] for r in shown)
        high = max(r[coord] for r in shown)
        padding = max((high - low) * .07, 1.e-6)
        limits[coord] = (low - padding, high + padding)
    for benchmark in benchmarks:
        fig, grid = plt.subplots(3, 3, figsize=(8.1, 6.8), sharex=True, sharey=True, layout="constrained")
        plotted = defaultdict(list)
        for r in states:
            if r["benchmark"] == benchmark and r["label"] in labels:
                plotted[(r["history"], r["label"], r["arm"], r["stage"])].append([r["pc1"], r["pc2"]])
        for ri, label in enumerate(labels):
            for ci, history in enumerate(HISTORIES):
                ax = grid[ri, ci]
                ax.set_xlim(*limits["pc1"])
                ax.set_ylim(*limits["pc2"])
                if ri == 0:
                    ax.set_title(methods[history] + " output prefix", fontweight="bold")
                if ci == 0:
                    ax.set_ylabel({"P0": "Prompt", "fork": "Before divergence", "Pans": "Answer position"}[label] +
                                  f"\nPC2 ({variance[1]:.1%})")
                if ri == len(labels) - 1:
                    ax.set_xlabel(f"PC1 ({variance[0]:.1%})")
                counts = []
                for arm in HISTORIES:
                    groups = [plotted[(history, label, arm, s)] for s in all_stages[arm]]
                    if not groups[0]:
                        continue
                    counts.append(len(groups[0]))
                    centers = np.asarray([np.mean(g, axis=0) for g in groups])
                    endpoints = np.asarray(groups[-1])
                    ax.scatter(*endpoints.T, s=4, alpha=.16, c=colors[arm], linewidths=0, rasterized=True)
                    ax.plot(*centers.T, color=colors[arm], lw=1.5)
                    for point, symbol in zip(centers, ("o", "X") if arm == "native" else ("o", "^", "X")):
                        ax.scatter(*point, marker=symbol, s=24, color=colors[arm], edgecolor="white",
                                   linewidth=.5, zorder=4)
                require(len(set(counts)) <= 1, "trajectory plot includes unmatched same-history paths")
                ax.text(.03, .95, f"n = {counts[0]}" if counts else "No aligned position", transform=ax.transAxes,
                        ha="left", va="top", color="#465460", fontsize=7)
        handles = [Line2D([], [], color=colors[a], label=methods[a]) for a in HISTORIES]
        handles += [Line2D([], [], color=".22", marker=m, linestyle="", label=name) for m, name in
                    (("o","Entry"), ("^","First update"), ("X","Exit / second update"))]
        fig.legend(handles=handles, loc="outside lower center", ncol=6, fontsize=7)
        fig.suptitle(benchmark + "  |  Absolute window states", x=.05, ha="left", fontweight="bold")
        save_figure(fig, out / f"{benchmark}_window_states")
        plt.close(fig)
        approach = ("Pans-8", "Pans-4", "Pans-1", "Pans")
        fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.3), sharex=True, sharey=True, layout="constrained")
        endpoints = defaultdict(dict)
        for r in states:
            if r["benchmark"] == benchmark and r["label"] in approach and r["stage"] == all_stages[r["arm"]][-1]:
                endpoints[(r["history"], r["arm"], r["panel_index"])][r["label"]] = (r["pc1"], r["pc2"])
        for ax, history in zip(axes, HISTORIES):
            matched_n = []
            for arm in HISTORIES:
                samples = [by_offset for (h, a, _), by_offset in endpoints.items()
                           if h == history and a == arm and all(s in by_offset for s in approach)]
                if not samples:
                    continue
                matched_n.append(len(samples))
                means = np.asarray([np.mean([sample[s] for sample in samples], axis=0) for s in approach])
                ax.plot(*means.T, color=colors[arm], lw=1.3)
                for xy, marker in zip(means, ("o", "^", "s", "X")):
                    ax.scatter(*xy, marker=marker, s=31, color=colors[arm], linewidth=.45, edgecolor="white")
            require(len(set(matched_n)) <= 1, "offset approach compares unmatched histories")
            ax.set_title(methods[history] + " output prefix", fontweight="bold")
            ax.set(xlim=limits["pc1"], ylim=limits["pc2"], xlabel=f"PC1 ({variance[0]:.1%})")
            ax.text(.03, .95, f"n = {matched_n[0] if matched_n else 0}", transform=ax.transAxes, va="top")
        axes[0].set_ylabel(f"PC2 ({variance[1]:.1%})")
        handles = [Line2D([], [], color=colors[a], label=methods[a]) for a in HISTORIES]
        handles += [Line2D([], [], color=".2", marker=m, linestyle="", label=s) for m,s in
                    zip(("o", "^", "s", "X"), ("−8", "−4", "−1", "Answer"))]
        fig.legend(handles=handles, loc="outside lower center", ncol=7, fontsize=7)
        fig.suptitle(benchmark + "  |  Window exit approaching the answer", x=.03, ha="left", fontweight="bold")
        save_figure(fig, out / f"{benchmark}_answer_approach")
        plt.close(fig)
    # The two histories within a question are paired internally and remain separate on each figure.
    for method in sorted({r["method"] for r in pairs if r.get("method") and r["label"] == "Pans"}):
        fig, axes = plt.subplots(1, len(benchmarks), squeeze=False, sharey=True,
                                 figsize=(max(4, 3.5 * len(benchmarks)), 3.4), layout="constrained")
        for ax, benchmark in zip(axes[0], benchmarks):
            ax.axvline(0, color="#9eabb3", lw=.8, zorder=0)
            for i, group in enumerate(STRATA):
                for history, shift in (("k2", .13), ("sfa", -.13)):
                    vals = [r["delta"] for r in pairs if r["label"] == "Pans" and r.get("method") == method
                            and r["benchmark"] == benchmark and r["stratum"] == group and r["history"] == history]
                    if not vals:
                        continue
                    lo, med, hi = np.percentile(vals, (25, 50, 75))
                    y = 3 - i + shift
                    ax.hlines(y, lo, hi, color=colors[history], lw=2)
                    ax.scatter(med, y, color=colors[history], s=18)
                    ax.text(1, y, f"{len(vals)}", transform=ax.get_yaxis_transform(), ha="right",
                            va="center", fontsize=7, color=colors[history], bbox={"facecolor":"white","edgecolor":"none","pad":0})
            ax.set_yticks([3, 2, 1, 0], ["Gain", "Loss", "Both correct", "Both noncorrect"])
            ax.set_ylim(-.45, 3.45)
            ax.set_xlabel("SFA − K2 answer margin (nats)")
            ax.set_title(benchmark, fontweight="bold")
            ax.margins(x=.12)
        handles = [Line2D([], [], color=colors[h], label=methods[h] + " output prefix") for h in ("k2", "sfa")]
        fig.legend(handles=handles, loc="outside lower center", ncol=2)
        fig.suptitle("Answer position  |  Median and interquartile range", x=.02, ha="left", fontweight="bold")
        save_figure(fig, out / ("paired_answer_margin_" + method))
        plt.close(fig)
    geom = [r for r in geometry if r["label"] == "Pans" and r["update"].startswith("residual_edit_")]
    if geom:
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), layout="constrained", squeeze=False)
        keys = [(b, h, t) for b in benchmarks for h in ("k2", "sfa") for t in ("t0", "t1")]
        for ax, col, xlabel in zip(axes[0], ("angle_degrees", "norm_ratio"),
                                   ("Residual rotation (degrees)", "Edited / original residual norm")):
            for i, (b, h, t) in enumerate(keys):
                vals = [r[col] for r in geom if r["benchmark"] == b and r["history"] == h
                        and r["update"] == "residual_edit_" + t and r[col] is not None]
                if vals:
                    lo, med, hi = np.percentile(vals, (25, 50, 75))
                    ax.hlines(i, lo, hi, color=colors[h], lw=2)
                    ax.scatter(med, i, s=18, color=colors[h])
            ax.set_yticks(range(len(keys)), [f"{b} · {methods[h]} prefix · {t}" for b, h, t in keys])
            ax.invert_yaxis()
            ax.set_xlabel(xlabel)
        fig.suptitle("Answer position  |  SFA edit on the same incoming state", x=.02, ha="left", fontweight="bold")
        save_figure(fig, out / "sfa_local_geometry")
        plt.close(fig)


def run(args):
    with args.panel.open(encoding="utf-8") as stream:
        panel = [json.loads(line) for line in stream if line.strip()]
    require(0 < len(panel) <= 128, "selection must contain 1–128 identities")
    require(len({row["panel_index"] for row in panel}) == len(panel), "nonunique panel index")
    require(len({(row["benchmark"], row["identity"]) for row in panel}) == len(panel), "duplicate identity")
    for row in panel:
        outcomes = [row["sources"][a]["outcome"] for a in HISTORIES]
        require(all(o in {"C", "W", "U"} for o in outcomes), "invalid original score")
        ordinary, spectral = [o == "C" for o in outcomes[1:]]
        group = {(True, True): "both_correct", (False, False): "both_noncorrect",
                 (False, True): "gain", (True, False): "loss"}[ordinary, spectral]
        require(group == row["stratum"], "historical stratum inconsistent with saved scores")
    canary = [row for row in panel if row["canary"]]
    require(all(n <= 8 for n in Counter(row["benchmark"] for row in canary).values()), "canary >8 per benchmark")
    if args.phase == "canary":
        panel = canary
        require(panel, "canary list is empty")
    else:
        actual = {p.name for p in (args.results / "records").iterdir() if p.is_dir()}
        require(actual == {f"{r['panel_index']:03d}" for r in panel}, "result directories do not match final panel")
    vectors, states, geometry, marks, scores, coverage = collect(panel, args.results, args.check_only)
    pairs = paired_margins(marks)
    fork_rows = fork_preferences(marks, panel)
    info = dict(phase=args.phase, n_questions=len(panel), n_paths=len(panel) * len(PATHS),
                counts_by_benchmark=dict(Counter(row["benchmark"] for row in panel)),
                n_aligned_answer_paths=sum(m["label"] == "Pans" for m in marks),
                n_scored_answer_paths=sum(m["label"] == "Pans" and m["options"] is not None for m in marks),
                n_comparable_token_forks=len(fork_rows))
    if args.check_only:
        print(json.dumps(info, ensure_ascii=False))
        return
    require(args.output is not None, "analysis requires --output (fresh analysis directory)")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), "analysis output must be empty")
    ratio, n_basis = shared_pca(vectors, states, out)
    info.update(pca_explained_ratio=ratio.tolist(), pca_fit_rows=n_basis,
                pca_repeat_max_l2=max(row["repeat_difference_norm"] for row in states))
    flags = ("label", "present", "missing_reason", "anchor_status", "truncated", "fork_status")
    csv_table(out, "landmark_coverage", coverage, BASE[:10] + flags)
    csv_table(out, "absolute_state_projections", states, BASE + ("label", "stage", "vector_index",
              "reference_index", "repeat_difference_norm", "pc1", "pc2"))
    csv_table(out, "within_state_geometry", geometry, BASE + ("label", "update", "before_norm", "after_norm",
              "norm_change", "norm_ratio", "difference_norm", "angle_degrees"))
    csv_table(out, "option_scores", scores, BASE + ("label", "choice", "surface", "token_ids", "score", "method", "margin"))
    pair_dims = tuple(k for k in BASE if k != "arm")
    csv_table(out, "same_prefix_margin_pairs", pairs, pair_dims + ("label", "method", "k2_margin", "sfa_margin",
              "delta", "sign", "reason"))
    summary = summarize_pairs(pairs)
    csv_table(out, "same_prefix_margin_summary", summary,
              ("benchmark", "stratum", "history", "label", "method", "n", "up", "tie", "down", "mean",
               "q25", "median", "q75"))
    csv_table(out, "readout_coverage", [dict(m, scored=int(m["options"] is not None)) for m in marks],
              BASE + ("label", "scored", "options_reason"))
    csv_table(out, "first_fork_token_preferences", fork_rows,
              tuple(k for k in BASE if k not in ("arm", "history")) + ("k2_token_id", "sfa_token_id",
              "k2_sfa_token_minus_k2_token", "sfa_sfa_token_minus_k2_token", "preference_shift"))
    strata = Counter((r["benchmark"], r["stratum"], r["sources"]["k2"]["outcome"], r["sources"]["sfa"]["outcome"])
                     for r in panel)
    csv_table(out, "sample_by_original_score", [dict(benchmark=b, stratum=s, k2=k, sfa=f, n=n)
              for (b,s,k,f),n in sorted(strata.items())], ("benchmark", "stratum", "k2", "sfa", "n"))
    draw_figures(states, pairs, geometry, ratio, out)
    (out / "readback.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    report = [
        "# 强制回放的隐藏状态与选项分差", "",
        f"本次回读为 {args.phase}。共 {len(panel)} 道题、{info['n_paths']} 条回放。"
        f"取得 {info['n_aligned_answer_paths']} 个答案位置，其中 {info['n_scored_answer_paths']} 个有选项分差。", "",
        "按历史转对、转失、均正确和均非正确选题。原评分的 C、W 和 U 单独保存在逐题表。"
        "表中的比例描述本次富集样本，推断范围为在 A100 上强制读入给定历史后的模型状态和预测。", "",
        "## 隐藏状态", "",
        f"全部基准、臂、历史和定位点共用一个中心和两条主轴。"
        f"PC1、PC2 分别解释 {ratio[0]:.2%}、{ratio[1]:.2%} 的原始平方离差。"
        f"拟合使用 {n_basis} 个原空间状态。每道题的同一模型、相同输入前缀、干预位置和阶段计一次。"
        "同一事件的多个定位标签、重复读入该前缀产生的投影沿用此基底。各面板使用相同轴限。", "",
        "状态图中，小点代表各题的终点，大标记连接各阶段在该组题目上的平均投影。"
        "Native 依次为窗口入口、原生出口。K2 和 SFA 依次为各自入口及两次循环更新后的状态。"
        "原空间核验表另存每臂首遍出口。P0 的向量取正式运行时实际干预行，"
        "选项读数取提示末位，二者绝对下标均保留。缓存提交遍历单独由运行元数据记录。", "",
        "临近答案的轨迹图连接各模型在答案前 8、4、1 个位置及答案预测位的窗口最终出口。"
        "每条源历史在四位置均可用的同一组题上取均值；该组题数写在图内。", "",
        "原空间表中，residual_edit_t0/t1 的两个残差来自同一输入状态的同一步 SFA 编辑，"
        "可直接解释原始残差转角、范数比与范数差。零向量对应的未定义量留空。"
        "accepted_state_t0/t1 描述各路径单步更新前后隐藏状态的变化。", "",
        "## 同一前缀的选项分差", "",
        "每个历史上的选项分差为正确项对数概率减最强错误项对数概率。两臂使用完全相同的前缀与候选 token，"
        "逐题取 SFA 减普通 K2。单 token 和完整候选续写分列。图示中点和线段为中位数与四分位范围，"
        "右侧给出该组配对题数。升、平、降按存储精度下的差值符号计数。", "",
        "普通 K2 历史上配对普通 K2 自身回放与 SFA 交叉回放；SFA 历史上配对普通 K2 交叉回放与 SFA 自身回放。"
        "同一题在两个历史上可以有两条观察。三个自身回放的终点各自依赖其历史；"
        "相同文字前缀上的臂差也包含先前各步的模型和缓存差异。", "",
        "首次分叉表按题计一次。在两条历史的最后一个共同前缀上，对两个实际分歧 token 计算"
        "“SFA 历史 token 对数概率减普通 K2 历史 token 对数概率”，并记录该偏好从 K2 模型到 SFA 模型的变化。", "",
        "| 基准 | 原分层 | 历史 | 分数类型 | 配对题 | 升 | 平 | 降 | 中位分差变化 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        if r["label"] == "Pans":
            report.append(f"| {r['benchmark']} | {r['stratum']} | {r['history']} | {r['method']} | {r['n']} | "
                          f"{r['up']} | {r['tie']} | {r['down']} | {r['median']:.4f} |")
    report.extend(["", "各定位点及缺失原因见 landmark_coverage.csv，评分可用性见 readout_coverage.csv。"
                   "同前缀逐题对照见 same_prefix_margin_pairs.csv；状态、原空间量与各选项分数均可按题目、历史和预测位置连接。"])
    (out / "回放结果.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path, help="root containing records/")
    parser.add_argument("--phase", choices=("canary", "full"), default="full")
    parser.add_argument("--check-only", action="store_true", help="validate without SciPy or matplotlib")
    parser.add_argument("--output", type=Path)
    run(parser.parse_args())
