"""Gemma extension of frozen Phase 13-2 v3.1 selection from already aggregated H/KL curves.

No sampling or model/data IO occurs here. The caller must supply the joint
stratified bootstrap curves; see the phase contract for their estimand.
"""
from __future__ import annotations

import math

from tflt.loopscope.phase6_mmlu5_v3_selector import (
    _fixed_tau_q, _fit_at_tau, _rank_anchored, compute_rate_statistics,
    decide_terminal,
)

BINDING = "P13_2_GEMMA4_FULLVOCAB_WIDTH4_MACRO_V1"
REPLICATES = 2000
SEED = 20261116


def _curves(value, boundary_count):
    if len(value) != 2 or any(len(v) != boundary_count for v in value):
        raise ValueError(f"Expected H/KL curves with shape (2,{boundary_count})")
    result = [[float(x) for x in v] for v in value]
    if not all(math.isfinite(x) for v in result for x in v):
        raise ValueError("Nonfinite trajectory is invalid, not ABSTAIN")
    return result


def _rates(curves):
    h, k = curves
    return ([h[j] - h[j + 1] for j in range(len(h) - 1)],
            [k[j + 1] - k[j] for j in range(len(h) - 1)])


def fit_turn(rates, start):
    """Unique, strictly dominant point turn, without bootstrap tau search."""
    values = rates[start:start + 4]
    rate_tol = 1e-12 * max(1.0, max(abs(v) for v in values))
    sst_tol = 4 * rate_tol ** 2
    entries = [_fit_at_tau(rates, start, 4, tau) for tau in range(start + 1, start + 4)]
    mean = math.fsum(values) / 4
    sst = math.fsum((v - mean) ** 2 for v in values)
    result = dict(entries=entries, tau=None, ties=[], dominant=False,
                  rate_tol=rate_tol, sst_tol=sst_tol, failure=None)
    if sst <= sst_tol or all(e["T"] <= rate_tol for e in entries):
        result["failure"] = "NO_MEASURABLE_TURN"
        return result
    qmax = max(e["Q"] for e in entries)
    ties = [e["tau"] for e in entries if math.isclose(e["Q"], qmax, rel_tol=1e-12, abs_tol=1e-12)]
    result["ties"] = ties
    if len(ties) != 1:
        result["failure"] = "TURN_TAU_TIE"
        return result
    result["tau"] = ties[0]
    result["dominant"] = qmax > 0.5 and not math.isclose(qmax, 0.5, rel_tol=1e-12, abs_tol=1e-12)
    if not result["dominant"]:
        result["failure"] = "TURN_NOT_DOMINANT"
    return result


def analyze(point, bootstrap, starts, *, formal=True):
    """Return JSON-compatible v3.1 candidate metrics and selection decision.

    ``point`` is (2,L+1), ``bootstrap`` is (2000,2,L+1), metric order H, KL.
    ``starts`` is the model-specific frozen ascending width-4 candidate list.
    ``formal=False`` is only for small mathematical tests. Neither seed nor
    draw identity can be inferred here; the caller owns that evidence.
    """
    if len(point) != 2:
        raise ValueError("Expected two metric curves")
    boundary_count = len(point[0])
    if boundary_count < 5:
        raise ValueError("A width-4 window needs at least five boundaries")
    starts = list(starts)
    if (not starts or any(type(s) is not int for s in starts)
            or starts != sorted(set(starts))
            or starts[0] < 0 or starts[-1] + 4 >= boundary_count):
        raise ValueError("Candidates must be unique ascending in-range width-4 starts")
    point = _curves(point, boundary_count)
    if (formal and len(bootstrap) != REPLICATES) or len(bootstrap) < 2:
        raise ValueError("Frozen analysis requires 2000 joint bootstrap curves")
    bootstrap = [_curves(b, boundary_count) for b in bootstrap]
    count = len(bootstrap)
    rates = _rates(point)
    rows = []
    for start in starts:
        stop = start + 4
        gh, gk = (point[0][start] - point[0][stop]) / 4, (point[1][stop] - point[1][start]) / 4
        turns = [fit_turn(r, start) for r in rates]
        common = all(t["dominant"] for t in turns) and turns[0]["tau"] == turns[1]["tau"]
        positive = gh > 0 and gk > 0
        row = dict(width=4, start=start, stop_exclusive=stop, end_inclusive=stop-1,
                   window_half_open=f"{start}:{stop}", window_layers_inclusive=f"{start}:{stop-1}",
                   boundary_entry=f"B_{start}", boundary_exit=f"B_{stop}",
                   Scorable=True, NetPositive=positive, AggregateCommonTurn=common,
                   G_H=gh, G_K=gk, S_RATE=math.sqrt(gh*gk) if positive else None,
                   S_TURN=None, S_RATE_TURN=None, common_tau=turns[0]["tau"] if common else None,
                   tau_candidates=list(range(start+1,stop)),
                   rH_window=rates[0][start:stop], rK_window=rates[1][start:stop],
                   point_rank=None, point_top_tie=False, tie_break_applied=False,
                   combined_rank_selection_frequency=None, selected=False, v3_failure_reasons=[])
        for metric, turn in zip(("H", "K"), turns):
            row[f"tau_{metric}"] = turn["tau"]
            row[f"turn_{metric}_by_tau"] = turn["entries"]
            row[f"turn_tau_tie_{metric}"] = turn["ties"]
            row[f"turn_strength_pass_{metric}"] = turn["dominant"]
            fit = next((e for e in turn["entries"] if e["tau"] == turn["tau"]), None)
            for field in ("T", "delta", "BSS", "WSS", "SST", "Q"):
                row[f"turn_{field}_{metric}"] = fit[field] if fit else None
            if turn["failure"]:
                row["v3_failure_reasons"].append(f"{turn['failure']}_{metric}")
        if common:
            row["S_TURN"] = math.sqrt(row["turn_Q_H"] * row["turn_Q_K"])
            if positive:
                row["S_RATE_TURN"] = row["S_RATE"] * row["S_TURN"]
        row.update(compute_rate_statistics(gh, gk,
            [(b[0][start] - b[0][stop])/4 for b in bootstrap],
            [(b[1][stop] - b[1][start])/4 for b in bootstrap]))
        row["EligibleV3"] = positive and common and row["RateStable"]
        if not positive:
            row["v3_failure_reasons"].append("NET_NOT_POSITIVE")
        if not row["RateStable"]:
            row["v3_failure_reasons"].append("RATE_NOT_STABLE")
        if all(t["tau"] is not None for t in turns) and turns[0]["tau"] != turns[1]["tau"]:
            row["v3_failure_reasons"].append("TURN_LOCATION_MISMATCH")
        rows.append(row)
    groups, ranks = _rank_anchored(rows)
    top = groups[0] if groups else []
    winner = top[0] if top else None
    eligible = [row for row in rows if row["EligibleV3"]]
    counts = {row["start"]: 0 for row in eligible}
    bootstrap_winners = []
    for b in bootstrap:
        rb = _rates(b)
        scores = []
        for row in eligible:
            start, stop, tau = row["start"], row["stop_exclusive"], row["common_tau"]
            gh, gk = (b[0][start]-b[0][stop])/4, (b[1][stop]-b[1][start])/4
            if gh <= 0 or gk <= 0:
                continue
            qh, qk = (_fixed_tau_q(r, start, 4, tau) for r in rb)
            if qh is None or qk is None:
                continue
            score = math.sqrt(gh*gk*qh*qk)
            if not math.isfinite(score):
                raise ValueError("Nonfinite bootstrap score")
            scores.append((start, score))
        if not scores:
            bootstrap_winners.append(None)
            continue
        anchor = max(score for _, score in scores)
        chosen = min(start for start, score in scores if math.isclose(score, anchor, rel_tol=1e-12, abs_tol=1e-12))
        counts[chosen] += 1
        bootstrap_winners.append([4, chosen])
    frequency = counts[winner[1]]/count if winner else None
    decision, _ = decide_terminal(len(eligible), frequency)
    selected_key = list(winner) if decision == "SELECTED_WINDOW" else None
    for row in rows:
        key = (4, row["start"])
        row["point_rank"] = ranks.get(key)
        row["point_top_tie"] = key in top
        row["tie_break_applied"] = any(key in group and len(group)>1 for group in groups)
        row["selected"] = list(key) == selected_key
        if row["EligibleV3"]:
            row["combined_rank_selection_frequency"] = counts[row["start"]]/count
    return dict(binding=BINDING, method_id="AGGREGATE_COMMON_TURN_V3_ABSOLUTE_RATE",
                method_version="3.1.0", boundary_count=boundary_count, layer_count=boundary_count-1,
                input_distribution_contract="full_vocabulary_H_KL_to_final",
                candidate_count=len(starts), widths=[4], starts=starts,
                replicates=count, expected_draw_seed=SEED, point_rank_score="S_RATE_TURN",
                turn_strength_Q_threshold=0.5, combined_rank_frequency_threshold=0.80,
                selector_decision=decision, decision=decision, selected_key=selected_key,
                selected_start=selected_key[1] if selected_key else None,
                selected_window=next((r["window_half_open"] for r in rows if r["selected"]),None),
                point_operational_winner=list(winner) if winner else None,
                point_top_tie_set=[list(k) for k in top],
                ranking_groups=[[list(k) for k in g] for g in groups],
                tie_break_applied=len(top)>1, top_frequency=frequency,
                bootstrap_winners=bootstrap_winners,
                bootstrap_no_winner_count=sum(w is None for w in bootstrap_winners),
                candidates=rows)

