#!/usr/bin/env python
"""Compare the scores of one or more runs with the true orthologs.

  python benchmark/scripts/evaluate.py --data data/toy --split test \
      --runs results/toy/alignment results/toy/sketch --out results/toy/evaluation

Writes to --out:
  metrics.tsv              Top-1, MRR, ties and failures per species pair, with 95% confidence intervals of Top-1.
                           MACRO is the mean over species pairs, MICRO is over all queries together
  per_task.tsv             rank of the true ortholog for every method and query
  paired_differences.tsv   difference in Top-1 between every two methods, with confidence intervals
  time.tsv                 time per query in ms
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluation.metrics import evaluate, read_times  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path, help="benchmark folder, e.g. data/random_6")
    parser.add_argument("--runs", nargs="+", required=True, type=Path, help="run folders to evaluate together")
    parser.add_argument("--split", default="test", choices=["validation", "test", "all"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--n-boot", type=int, default=1000, help="bootstrap samples for confidence intervals")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} already has files in it; choose another folder")
    try:
        per_task, metrics, differences = evaluate(args.data, args.runs, args.split, args.n_boot)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"error: {error}")

    args.out.mkdir(parents=True, exist_ok=True)
    tables = {"metrics": metrics, "per_task": per_task, "paired_differences": differences}
    times = [table for table in map(read_times, args.runs) if table is not None]
    if times:
        times = pd.concat(times)
        times = times[times.task_id.isin(per_task.task_id)]
        tables["time"] = times.groupby("method_id").total_ms.agg(["mean", "median"]).reset_index()
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.tsv", sep="\t", index=False, float_format="%.4f")
    print(metrics.to_string(index=False, float_format="%.3f"))
    print(f"\ncomplete: {not per_task.failed.any()}")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
