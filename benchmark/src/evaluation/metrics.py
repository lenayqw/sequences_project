"""Compare the scores of the methods with the true orthologs.

The candidates of a query are ranked by score. Ties are broken alphabetically by gene id. If a candidate has no valid
score, the query has failed and counts as wrong.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.files import tsv_path

SCORE_COLS = ["run_id", "benchmark_version", "task_id", "candidate_gene_id", "method_id", "score", "status"]
MACRO = "MACRO (mean over species pairs)"
MICRO = "MICRO (all queries together)"


def load_benchmark(data_dir, split="test"):
    """Return the labelled candidates of one split, and the benchmark's manifest."""
    data_dir = Path(data_dir)
    if not (data_dir / "manifest.json").exists():
        raise FileNotFoundError(f"{data_dir} is not a benchmark folder (no manifest.json)")
    manifest = json.loads((data_dir / "manifest.json").read_text())
    queries = pd.read_csv(tsv_path(data_dir / "queries.tsv"), sep="\t", dtype=str)
    candidates = pd.read_csv(tsv_path(data_dir / "candidates.tsv"), sep="\t",
                             dtype={"task_id": str, "query_uid": str, "candidate_gene_id": str})
    candidates = candidates.merge(queries[["query_uid", "species_pair", "split", "group_key"]],
                                  on="query_uid", how="left")
    if split != "all":
        candidates = candidates[candidates.split == split]
    return candidates.reset_index(drop=True), manifest


def read_scores(run_dir, benchmark_version):
    """Read the scores of one run folder and check that they belong to the benchmark."""
    path = tsv_path(Path(run_dir) / "pair_scores.tsv")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; is {run_dir} a run folder?")
    scores = pd.read_csv(path, sep="\t", dtype={column: str for column in SCORE_COLS if column != "score"})
    missing = set(SCORE_COLS) - set(scores.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    other_versions = set(scores.benchmark_version) - {benchmark_version}
    if other_versions:
        raise ValueError(f"{path}: benchmark_version is {other_versions}, expected {benchmark_version}")
    scores["score"] = pd.to_numeric(scores.score, errors="coerce")
    return scores


def read_times(run_dir):
    """Time per query in ms (mean over the repeats) of every method in a run folder; None if it was not timed."""
    path = tsv_path(Path(run_dir) / "task_timings.tsv")
    if not path.exists():
        return None
    times = pd.read_csv(path, sep="\t", dtype={"task_id": str})
    return times[times.status == "ok"].groupby(["method_id", "task_id"]).total_ms.mean().reset_index()


def rank_tasks(candidates, scores):
    """One row per method and query: rank of the true ortholog, Top-1, reciprocal rank, ties and failures."""
    tables = []
    for method, method_scores in scores.groupby("method_id", sort=True):
        tasks = rank_one_method(candidates, method_scores)
        tasks.insert(0, "method_id", method)
        tables.append(tasks.reset_index())
    return pd.concat(tables, ignore_index=True)


def rank_one_method(candidates, scores):
    """Rank the true ortholog of every query, using the scores of one method."""
    key = ["task_id", "candidate_gene_id"]
    scored = candidates.merge(scores[key + ["score", "status"]], on=key, how="left")
    valid = (scored.status == "ok") & np.isfinite(scored.score.astype(float))

    orthologs = scored[scored.is_ortholog == 1].set_index("task_id")
    ortholog_score = scored.task_id.map(orthologs.score)
    ortholog_id = scored.task_id.map(orthologs.candidate_gene_id)
    tied = scored.score == ortholog_score
    best_score = scored.groupby("task_id").score.transform("max")
    tasks = scored.assign(
        failed=~valid,
        ahead=(scored.score > ortholog_score) | (tied & (scored.candidate_gene_id < ortholog_id)),
        at_top=scored.score == best_score,
    ).groupby("task_id", sort=False).agg(
        species_pair=("species_pair", "first"), group_key=("group_key", "first"),
        failed=("failed", "any"), rank=("ahead", "sum"), n_at_top=("at_top", "sum"))

    tasks["rank"] = (tasks["rank"] + 1.0).where(~tasks.failed, np.inf)
    tasks["top1"] = (tasks["rank"] == 1).astype(float)
    tasks["rr"] = 1 / tasks["rank"]
    tasks["tied"] = (tasks.pop("n_at_top") > 1) & ~tasks.failed
    return tasks


def summarize(per_task):
    """Accuracy per method and species pair, plus the MACRO and MICRO averages."""
    columns = dict(n_queries=("top1", "size"), n_failed=("failed", "sum"), top1=("top1", "mean"), mrr=("rr", "mean"),
                   tied=("tied", "mean"))
    by_pair = per_task.groupby(["method_id", "species_pair"]).agg(**columns).reset_index()
    macro = by_pair.groupby("method_id").agg(n_queries=("n_queries", "sum"), n_failed=("n_failed", "sum"),
                                             top1=("top1", "mean"), mrr=("mrr", "mean"), tied=("tied", "mean"))
    micro = per_task.groupby("method_id").agg(**columns)
    averages = [table.reset_index().assign(species_pair=name) for name, table in ((MACRO, macro), (MICRO, micro))]
    return pd.concat([by_pair] + averages, ignore_index=True)


def bootstrap(per_task, n_boot=1000):
    """95% confidence intervals of Top-1, and of the difference between every two methods.

    Groups of related queries (group_key) are resampled, not single queries. All methods use the same
    resampled groups, so the differences are paired. Returns (intervals, differences).
    """
    rng = np.random.default_rng(0)
    methods = sorted(per_task.method_id.unique())
    pairs = sorted(per_task.species_pair.unique())
    groups = sorted(per_task.group_key.unique())
    group_index = {group: i for i, group in enumerate(groups)}
    # group_counts[b, g]: how often group g is drawn in bootstrap sample b
    group_counts = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=n_boot)

    top1 = {}  # (method, species pair) -> Top-1 in every bootstrap sample
    for method in methods:
        method_tasks = per_task[per_task.method_id == method]
        for pair in pairs:
            tasks = method_tasks[method_tasks.species_pair == pair]
            weights = group_counts[:, tasks.group_key.map(group_index).to_numpy()]
            n_drawn = weights.sum(axis=1)
            n_correct = weights @ tasks.top1.to_numpy()
            top1[(method, pair)] = np.where(n_drawn > 0, n_correct / np.maximum(n_drawn, 1), np.nan)
        top1[(method, MACRO)] = np.nanmean(np.vstack([top1[(method, pair)] for pair in pairs]), axis=0)

    intervals = pd.DataFrame([
        dict(method_id=method, species_pair=pair, top1_ci_low=np.nanpercentile(samples, 2.5),
             top1_ci_high=np.nanpercentile(samples, 97.5))
        for (method, pair), samples in top1.items()])
    differences = []
    for method_a, method_b in itertools.combinations(methods, 2):
        for pair in pairs + [MACRO]:
            samples = top1[(method_a, pair)] - top1[(method_b, pair)]
            differences.append(dict(method_a=method_a, method_b=method_b, species_pair=pair,
                                    mean_diff_top1=np.nanmean(samples), ci_low=np.nanpercentile(samples, 2.5),
                                    ci_high=np.nanpercentile(samples, 97.5)))
    return intervals, pd.DataFrame(differences)


def evaluate(data_dir, run_dirs, split="test", n_boot=1000):
    """Evaluate all methods in `run_dirs`. Returns (per_task, metrics, differences)."""
    candidates, manifest = load_benchmark(data_dir, split)
    scores = pd.concat([read_scores(run_dir, manifest["version"]) for run_dir in run_dirs], ignore_index=True)
    scores = scores[scores.task_id.isin(set(candidates.task_id))]
    if scores.empty:
        raise ValueError(f"no scores for any {split} query")
    if scores.duplicated(["method_id", "task_id", "candidate_gene_id"]).any():
        raise ValueError("duplicate scores for a method and candidate; evaluate one run per method")
    per_task = rank_tasks(candidates, scores)
    intervals, differences = bootstrap(per_task, n_boot)
    metrics = summarize(per_task).merge(intervals, how="left", on=["method_id", "species_pair"])
    return per_task, metrics, differences
