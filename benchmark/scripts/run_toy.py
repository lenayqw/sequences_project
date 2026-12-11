#!/usr/bin/env python
"""Run every method on the toy data, evaluate them, and compare with the expected accuracy.

  python benchmark/scripts/run_toy.py

Takes about 10 seconds. Prints every command it runs and writes to results/toy, which is replaced every time.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmark/src"))
from evaluation.metrics import MACRO  # noqa: E402

DATA, OUT = "data/toy", "results/toy"
EXPECTED = REPO / "benchmark/configs/toy_expected_top1.tsv"


def steps():
    """The commands to run, in order."""
    scripts, configs = "benchmark/scripts", "benchmark/configs"
    data = ["--data", DATA, "--split", "test"]
    return [
        ("Smith-Waterman alignment of DNA and protein",
         [f"{scripts}/run_alignment.py", *data, "--out", f"{OUT}/alignment"]),
        ("k-mer Jaccard and MinHash on DNA and protein",
         [f"{scripts}/run_sketch.py", *data, "--config", f"{configs}/sketch.yaml", "--out", f"{OUT}/sketch"]),
        ("the same methods on 3Di structure strings",
         ["benchmark/structure_3di/run_3di_methods.py", *data, "--out", f"{OUT}/structure"]),
        ("adaptive method: protein MinHash first, protein alignment if unsure",
         [f"{scripts}/run_adaptive.py", "--mode", "infer", *data, "--config", f"{configs}/selector_toy.yaml",
          "--warm", "--out", f"{OUT}/adaptive"]),
        ("evaluation",
         [f"{scripts}/evaluate.py", *data, "--runs", f"{OUT}/alignment", f"{OUT}/sketch", f"{OUT}/structure",
          f"{OUT}/adaptive", "--out", f"{OUT}/evaluation"]),
    ]


def compare_with_expected(metrics_file):
    """Print measured and expected Top-1 side by side. Returns True if they agree."""
    metrics = pd.read_csv(metrics_file, sep="\t")
    measured = metrics[metrics.species_pair == MACRO].set_index("method_id").top1
    table = pd.read_csv(EXPECTED, sep="\t", index_col="method_id")
    table["measured_top1"] = measured
    table["same"] = (table.measured_top1 - table.expected_top1).abs() < 0.001
    print(table.to_string())
    return table.same.all()


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    shutil.rmtree(REPO / OUT, ignore_errors=True)
    commands = steps()
    for number, (description, command) in enumerate(commands, start=1):
        print(f"\n[{number}/{len(commands)}] {description}\n$ python {' '.join(command)}", flush=True)
        finished = subprocess.run([sys.executable, *command], cwd=REPO)
        if finished.returncode != 0:
            sys.exit(f"error: step {number} failed, see the message above")

    print("\nTop-1 accuracy on the toy test split:")
    if not compare_with_expected(REPO / OUT / "evaluation/metrics.tsv"):
        sys.exit("error: the accuracy differs from the expected values")
    print("\nAll methods give the expected accuracy.")


if __name__ == "__main__":
    main()
