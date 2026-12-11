#!/usr/bin/env python
"""Compute the accuracy and time of every method from the saved test runs in results/<benchmark>/final_runs/.

  python benchmark/scripts/make_report_tables.py --out results/check

Writes to --out:
  per_query/<benchmark>.tsv.gz   rank of the true ortholog for every method and query
  accuracy.tsv                   accuracy of every method per benchmark and species pair
  adaptive.tsv                   adaptive method compared with protein SW
  time.tsv                       time per query
  tables.md                      the main results as readable tables
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmark/src"))
from data.files import tsv_path  # noqa: E402
from evaluation.labels import BENCHMARKS, METHOD_LABELS, SPECIES_PAIRS  # noqa: E402
from evaluation.metrics import MACRO, MICRO, evaluate, read_times  # noqa: E402

TIMED_RUNS = {  # start of the run folder's name: how the target sequences were prepared
    "alignment": "", "sketch": "built per query", "sketch-warm": "precomputed",
    "sketch-batched": "precomputed, batched", "adaptive": "", "adaptive-batched": "batched",
}
PAGE = """# Test results

Made by `benchmark/scripts/make_report_tables.py` from the scores in `results/<benchmark>/final_runs/`.

## Top-1 accuracy (%) per benchmark

Mean over species pairs.

{accuracy}

## Top-1 accuracy (%) per species pair

Random negatives, 6 candidates.

{species_pairs}

## Time per query (ms)

Mean over the test queries, one thread. The benchmarks were timed on different computers, so compare times only within
a column. The 3Di methods were timed on another computer and are left out.

{times}
"""


def evaluate_benchmark(benchmark, n_boot):
    """Return the per-query results, the accuracies, and the adaptive method's difference to protein SW."""
    folder = REPO / "results" / benchmark / "final_runs"
    runs = [folder / "structure-3di-test", folder / "adaptive-test"]
    if benchmark == "random_6":
        runs += [folder / "alignment-test", folder / "sketch-test"]
    else:
        runs += [folder / f"alignment-{method}-test" for method in ("dna_sw", "protein_sw")]
        runs += [folder / f"sketch-{method}-test"
                 for method in ("dna_jaccard", "dna_minhash", "protein_jaccard", "protein_minhash")]
    per_task, metrics, differences = evaluate(REPO / "data" / benchmark, runs, "test", n_boot)
    differences = differences.set_index(["method_a", "method_b", "species_pair"])
    return per_task, metrics, differences.loc[("adaptive", "protein_sw", MACRO)]


def time_table(benchmark):
    """Mean time per query of every timed run, and the seconds spent on precomputing the sketches."""
    folder = REPO / "results" / benchmark / "final_runs"
    rows = []
    for kind, sketches in TIMED_RUNS.items():
        runs = [folder / f"{kind}-test"] + [folder / f"{kind}-{method}-test" for method in METHOD_LABELS]
        for run in filter(Path.exists, runs):
            index_file = run / "index_build.tsv"
            index_ms = pd.read_csv(index_file, sep="\t").build_ms.sum() if index_file.exists() else 0
            for method, ms in read_times(run).groupby("method_id").total_ms:
                rows.append(dict(benchmark=benchmark, method_id=method, sketches=sketches, mean_ms=ms.mean(),
                                 median_ms=ms.median(), precompute_s=index_ms / 1000))
    return pd.DataFrame(rows)


def compare_adaptive(benchmark, metrics, difference, times):
    """Accuracy, share of queries answered without alignment, and speedup of the adaptive method."""
    top1 = metrics[metrics.species_pair == MACRO].set_index("method_id").top1
    ms = times.set_index(["method_id", "sketches"]).mean_ms
    decisions = pd.read_csv(tsv_path(REPO / "results" / benchmark / "final_runs/adaptive-test/decisions.tsv"), sep="\t")
    return dict(benchmark=benchmark, protein_sw_top1=top1.protein_sw, adaptive_top1=top1.adaptive,
                diff_top1=difference.mean_diff_top1, diff_ci_low=difference.ci_low, diff_ci_high=difference.ci_high,
                skipped_sw=(decisions.selected_method == "protein_minhash").mean(),
                speedup=ms["protein_sw", ""] / ms["adaptive", ""],
                speedup_batched=ms["protein_sw", ""] / ms.get(("adaptive", "batched"), float("nan")))


def markdown(table, decimals):
    """Format a data frame as a markdown table. Missing values are left empty."""
    lines = ["| " + " | ".join([table.index.name] + list(table.columns)) + " |", "|---" * (table.shape[1] + 1) + "|"]
    for name, row in table.iterrows():
        cells = ["" if pd.isna(value) else f"{value:.{decimals}f}" for value in row]
        lines.append("| " + " | ".join([str(name)] + cells) + " |")
    return "\n".join(lines)


def write_page(path, accuracy, times):
    """Write tables.md."""
    top1 = accuracy.assign(top1=100 * accuracy.top1)
    macro = top1[top1.species_pair == MACRO].pivot(index="method_id", columns="benchmark", values="top1")
    by_pair = top1[top1.benchmark == "random_6"].pivot(index="species_pair", columns="method_id", values="top1")
    by_pair = by_pair.reindex(SPECIES_PAIRS + [MACRO, MICRO])[list(METHOD_LABELS)]
    ms = times.assign(method=[METHOD_LABELS[row.method_id] + (f" ({row.sketches})" if row.sketches else "")
                              for row in times.itertuples()])
    ms = ms.pivot(index="method", columns="benchmark", values="mean_ms")
    used = [benchmark for benchmark in BENCHMARKS if benchmark in macro]
    path.write_text(PAGE.format(
        accuracy=markdown(macro.loc[list(METHOD_LABELS), used].rename(index=METHOD_LABELS, columns=BENCHMARKS)
                          .rename_axis("method"), 1),
        species_pairs=markdown(by_pair.rename(columns=METHOD_LABELS).rename_axis("species pair"), 1),
        times=markdown(ms[used].rename(columns=BENCHMARKS), 2)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap samples for confidence intervals")
    args = parser.parse_args()

    (args.out / "per_query").mkdir(parents=True, exist_ok=True)
    accuracy, adaptive, times = [], [], []
    for benchmark in BENCHMARKS:
        print(f"evaluating {benchmark}", flush=True)
        try:
            per_task, metrics, difference = evaluate_benchmark(benchmark, args.n_boot)
        except (FileNotFoundError, ValueError) as error:
            sys.exit(f"error: {error}")
        per_task.to_csv(args.out / f"per_query/{benchmark}.tsv.gz", sep="\t", index=False)
        metrics.insert(0, "benchmark", benchmark)
        accuracy.append(metrics)
        times.append(time_table(benchmark))
        adaptive.append(compare_adaptive(benchmark, metrics, difference, times[-1]))

    accuracy, times = pd.concat(accuracy, ignore_index=True), pd.concat(times, ignore_index=True)
    accuracy.to_csv(args.out / "accuracy.tsv", sep="\t", index=False)
    pd.DataFrame(adaptive).to_csv(args.out / "adaptive.tsv", sep="\t", index=False)
    times.to_csv(args.out / "time.tsv", sep="\t", index=False)
    write_page(args.out / "tables.md", accuracy, times)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
