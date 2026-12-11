"""Reading tasks and writing run folders."""
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from data.files import open_file, tsv_path

REPO = Path(__file__).resolve().parents[3]
PAIR_COLUMNS = ["run_id", "benchmark_version", "task_id", "candidate_gene_id", "method_id", "score", "status"]
TIMING_COLUMNS = ["run_id", "task_id", "method_id", "repeat", "preprocess_ms", "feature_ms", "score_ms",
                  "select_ms", "total_ms", "cache_mode", "n_candidates", "status"]
ERROR_COLUMNS = ["task_id", "candidate_gene_id", "method_id", "error_type", "message"]
INDEX_COLUMNS = ["run_id", "method_id", "target_species", "n_genes", "build_ms"]


def read_tsv(path):
    """Rows of a table as dictionaries."""
    with open_file(path) as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path, columns, rows):
    """Write rows to a table."""
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def read_scores(run_dir, method_id):
    """Scores of one method from a run folder."""
    scores = pd.read_csv(tsv_path(Path(run_dir) / "pair_scores.tsv"), sep="\t",
                         dtype={"task_id": str, "candidate_gene_id": str, "method_id": str, "status": str,
                                "run_id": str, "benchmark_version": str})
    return scores[scores.method_id == method_id]


def read_task_ms(run_dir, method_id):
    """Mean time per task, or None if the run has no timings."""
    path = tsv_path(Path(run_dir) / "task_timings.tsv")
    if not path.exists():
        return None
    timings = pd.read_csv(path, sep="\t", dtype={"task_id": str, "method_id": str, "status": str})
    timings = timings[(timings.method_id == method_id) & (timings.status == "ok")]
    return timings.groupby("task_id")[["preprocess_ms", "score_ms", "total_ms"]].mean()


def load_tasks(data_dir, split):
    """Queries and candidates of one split, without the answers."""
    data_dir = Path(data_dir)
    queries = {row["query_uid"]: row for row in read_tsv(data_dir / "queries.tsv")}
    tasks = {}
    for row in read_tsv(data_dir / "candidates.tsv"):
        query = queries[row["query_uid"]]
        if split != "all" and query["split"] != split:
            continue
        task = tasks.setdefault(row["task_id"], {"task_id": row["task_id"], "query_gene_id": query["query_gene_id"],
                                                 "candidate_ids": []})
        task["candidate_ids"].append(row["candidate_gene_id"])
    return list(tasks.values())


def benchmark_version(data_dir):
    """Version name of a benchmark folder."""
    return json.loads((Path(data_dir) / "manifest.json").read_text())["version"]


def new_out_dir(path):
    """Create an output folder; stop if it already has files."""
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        sys.exit(f"{path} already has files in it; choose another --out folder")
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_info(data_dir=None):
    """Code version, command, packages and machine, saved with every run."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    changed = subprocess.run(["git", "status", "--porcelain", "benchmark/src", "benchmark/scripts"], cwd=REPO,
                             capture_output=True, text=True).stdout.strip()
    cpu_model = ""
    if Path("/proc/cpuinfo").exists():
        cpu_model = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                          if line.startswith("model name")), "")
    info = {"code_commit": commit + ("+uncommitted" if changed else ""), "command": " ".join(sys.argv),
            "versions": {"python": platform.python_version(),
                         **{p: importlib.metadata.version(p) for p in ["sourmash", "numpy", "pandas", "pyyaml"]}},
            "hardware": {"host": platform.node(), "cpu_model": cpu_model, "logical_cpus": os.cpu_count(),
                         "slurm_job_id": os.environ.get("SLURM_JOB_ID")},
            "date_utc": datetime.now(timezone.utc).isoformat()}
    if data_dir is not None:
        info["data_dir"] = str(data_dir)
        info["benchmark_version"] = benchmark_version(data_dir)
        info["benchmark_manifest_sha256"] = hashlib.sha256((Path(data_dir) / "manifest.json").read_bytes()).hexdigest()
    return info


def write_json(path, data):
    """Save a dictionary as JSON."""
    Path(path).write_text(json.dumps(data, indent=2, default=str))
