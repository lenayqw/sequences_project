"""Replay every policy on saved validation runs and pick the operating point."""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive.policy import top_and_margin
from evaluation.metrics import load_benchmark, rank_tasks
from data.files import tsv_path
from sketch.io_utils import read_scores, read_task_ms

SKETCH_METHODS = ["dna_minhash", "protein_minhash"]
ALIGN_METHODS = ["dna_sw", "protein_sw"]
QUANTILES = [0, 25, 50, 75, 90, 100]
TOLERANCES = [0.0, 0.005, 0.01, 0.02, 0.05]
PRIMARY_TOLERANCE = 0.01


def load_cache(data_dir, run_dirs, split):
    """Per-task correctness, cost and sketch confidence from saved runs."""
    cands, manifest = load_benchmark(data_dir, split=split)
    task_ids = list(dict.fromkeys(cands.task_id))
    candidates = {t: list(g.candidate_gene_id) for t, g in cands.groupby("task_id", sort=False)}
    species = cands.groupby("task_id").species_pair.first().loc[task_ids].to_numpy()
    cache = {"task_ids": task_ids, "species": species, "candidates": candidates, "scores": {}, "correct": {},
             "rr": {}, "cost": {}, "top": {}, "margin": {}, "benchmark_version": manifest["version"]}

    for method_id, run_dir in run_dirs.items():
        scores = read_scores(run_dir, method_id)
        scores = scores[scores.task_id.isin(set(task_ids))]
        per_task = rank_tasks(cands, scores).set_index("task_id").loc[task_ids]
        cache["correct"][method_id] = per_task.top1.to_numpy(dtype=float)
        cache["rr"][method_id] = per_task.rr.to_numpy(dtype=float)

        value = np.where(scores.status == "ok", scores.score.astype(float), np.nan)
        lookup = dict(zip(zip(scores.task_id, scores.candidate_gene_id), value))
        cache["scores"][method_id] = {t: [lookup.get((t, c), np.nan) for c in candidates[t]] for t in task_ids}

        times = read_task_ms(run_dir, method_id)
        cache["cost"][method_id] = (np.full(len(task_ids), np.nan) if times is None
                                    else times.total_ms.reindex(task_ids).to_numpy(dtype=float))

        if method_id in SKETCH_METHODS:
            pairs = [top_and_margin(cache["scores"][method_id][t], candidates[t])[:2] for t in task_ids]
            cache["top"][method_id] = np.array([np.nan if v is None else v for v, _ in pairs], dtype=float)
            cache["margin"][method_id] = np.array([np.nan if v is None else v for _, v in pairs], dtype=float)
    return cache


def threshold_grid(values):
    """Thresholds to try for the top score."""
    # Candidate thresholds are quantiles of the informative values; None = a stage that never accepts.
    informative = values[np.isfinite(values) & (values > 0)]
    grid = sorted({float(np.percentile(informative, q)) for q in QUANTILES}) if len(informative) else []
    return grid + [None]


def margin_grid(margins, tops):
    """Thresholds to try for the margin."""
    values = margins[np.isfinite(tops) & (tops > 0) & np.isfinite(margins)]
    grid = {0.0} | ({float(np.percentile(values, q)) for q in QUANTILES} if len(values) else set())
    return sorted(grid) + [None]


def enumerate_policies(cache):
    """All strategies to compare."""
    available = set(cache["correct"])
    policies = [{"policy_id": "fixed__" + m, "family": "fixed", "stages": [],
                 "fallback": {"type": "fixed", "method": m}} for m in sorted(available)]

    options = {}
    for method_id in SKETCH_METHODS:
        if method_id in available:
            tops = threshold_grid(cache["top"][method_id])
            margins = margin_grid(cache["margin"][method_id], cache["top"][method_id])
            options[method_id] = [{"method": method_id, "min_top": t, "min_margin": m}
                                  for t in tops for m in margins if (t is None) == (m is None)]
    both = all(m in options for m in SKETCH_METHODS)

    families = []
    for align in ALIGN_METHODS:
        if align in available:
            families += [(s + "__" + align, [s], {"type": "fixed", "method": align}) for s in SKETCH_METHODS
                         if s in options]
            if both:
                families.append(("dna_minhash+protein_minhash__" + align, SKETCH_METHODS,
                                 {"type": "fixed", "method": align}))
    if both:
        families.append(("dna_minhash__protein_minhash", ["dna_minhash"],
                         {"type": "fixed", "method": "protein_minhash"}))
    if all(m in available for m in ALIGN_METHODS) and "dna_minhash" in options:
        for stages in (["dna_minhash"], SKETCH_METHODS):
            if all(m in options for m in stages):
                for threshold in threshold_grid(cache["top"]["dna_minhash"])[:-1]:
                    families.append(("+".join(stages) + "__dna_top_switch", stages,
                                     {"type": "dna_top_switch", "threshold": threshold,
                                      "high": "dna_sw", "low": "protein_sw"}))

    counter = 0
    for family, stages, fallback in families:
        for combo in itertools.product(*[options[m] for m in stages]):
            counter += 1
            policies.append({"policy_id": f"{family}__{counter}", "family": family,
                             "stages": [dict(s) for s in combo], "fallback": dict(fallback)})
    return policies


def replay(policy, cache):
    """run_policy on all tasks at once: chosen method and cost."""
    n = len(cache["task_ids"])
    remaining = np.ones(n, dtype=bool)
    selected = np.empty(n, dtype=object)
    cost = np.zeros(n)
    charged = {}

    def charge(method_id, mask):
        # A method already run on a task is not paid for twice.
        done = charged.setdefault(method_id, np.zeros(n, dtype=bool))
        cost[mask & ~done] += cache["cost"][method_id][mask & ~done]
        done |= mask

    for stage in policy["stages"]:
        method_id = stage["method"]
        charge(method_id, remaining.copy())
        if stage["min_top"] is None or stage["min_margin"] is None:
            continue
        top, margin = cache["top"][method_id], cache["margin"][method_id]
        with np.errstate(invalid="ignore"):
            accept = remaining & np.isfinite(top) & (top > 0) & (top >= stage["min_top"]) & \
                (margin >= stage["min_margin"])
        selected[accept] = method_id
        remaining &= ~accept

    fallback = policy["fallback"]
    if fallback["type"] == "fixed":
        selected[remaining] = fallback["method"]
        charge(fallback["method"], remaining.copy())
    else:
        dna_top = cache["top"]["dna_minhash"]
        with np.errstate(invalid="ignore"):
            high = remaining & np.isfinite(dna_top) & (dna_top > 0) & (dna_top >= fallback["threshold"])
        low = remaining & ~high
        selected[high], selected[low] = fallback["high"], fallback["low"]
        charge(fallback["high"], high)
        charge(fallback["low"], low)
    return selected, cost


def summarize_policy(policy, cache):
    """Accuracy and mean time of one strategy."""
    selected, cost = replay(policy, cache)
    correct, rr = np.zeros(len(selected)), np.zeros(len(selected))
    for method_id in set(selected):
        mask = selected == method_id
        correct[mask] = cache["correct"][method_id][mask]
        rr[mask] = cache["rr"][method_id][mask]
    species = cache["species"]
    names = sorted(set(species))
    row = {"policy_id": policy["policy_id"], "family": policy["family"],
           "macro_top1": float(np.mean([correct[species == s].mean() for s in names])),
           "micro_top1": float(correct.mean()),
           "macro_mrr": float(np.mean([rr[species == s].mean() for s in names])),
           "est_mean_ms": float(cost.mean()), "est_median_ms": float(np.median(cost)),
           "policy_json": json.dumps({"stages": policy["stages"], "fallback": policy["fallback"]}, sort_keys=True)}
    for method_id in sorted(cache["correct"]):
        row["use_" + method_id] = float((selected == method_id).mean())
    return row


def best_fixed(table):
    """Most accurate single method."""
    return table[table.family == "fixed"].sort_values(["macro_top1", "macro_mrr"], ascending=False).iloc[0]


def fastest_within(table, best, tolerance):
    """Fastest policy at most `tolerance` below the best single method."""
    ok = table[table.macro_top1 >= best.macro_top1 - tolerance - 1e-12]
    return ok.sort_values(["est_mean_ms", "macro_top1", "policy_id"], ascending=[True, False, True]).iloc[0]


def choose_operating_points(table):
    """Fastest strategy for each allowed accuracy loss."""
    best = best_fixed(table)
    points = []
    for tolerance in TOLERANCES:
        chosen = fastest_within(table, best, tolerance)
        points.append({"tolerance": tolerance, "primary": tolerance == PRIMARY_TOLERANCE,
                       "best_fixed_policy": best.policy_id, "best_fixed_macro_top1": best.macro_top1,
                       "best_fixed_est_mean_ms": best.est_mean_ms, "policy_id": chosen.policy_id,
                       "family": chosen.family, "macro_top1": chosen.macro_top1, "macro_mrr": chosen.macro_mrr,
                       "est_mean_ms": chosen.est_mean_ms,
                       "est_speedup_vs_best_fixed": best.est_mean_ms / chosen.est_mean_ms,
                       "policy_json": chosen.policy_json})
    return pd.DataFrame(points)
