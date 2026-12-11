#!/usr/bin/env python
"""Score every candidate with Smith-Waterman (dna_sw, protein_sw).

Writes pair_scores.tsv, task_timings.tsv, errors.tsv and run_manifest.json to --out.

Example:
  python benchmark/scripts/run_alignment.py --data data/random_6 --split validation \
      --workers 1 --repeats 3 --warmup 10 --out results/random_6/alignment-validation
"""
import argparse
import json
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import parasail
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alignment import sw  # noqa: E402
from data.files import read_fasta, sequence_file, tsv_path  # noqa: E402

SCORE_COLS = ["run_id", "benchmark_version", "task_id", "candidate_gene_id", "method_id", "score", "status"]
TIMING_COLS = ["run_id", "task_id", "method_id", "repeat", "preprocess_ms", "feature_ms", "score_ms",
               "select_ms", "total_ms", "cache_mode", "n_candidates", "status"]
ERROR_COLS = ["task_id", "candidate_gene_id", "method_id", "error_type", "message"]
FASTA = {"dna": "dna.fasta", "protein": "protein.fasta"}


# worker state, set once per process
_seqs = {}
_cfgs = {}


def init_worker(seqs, cfgs):
    """Give a worker process the sequences and settings."""
    _seqs.update(seqs)
    _cfgs.update(cfgs)


def score_task(job):
    """Align one query against all of its candidates and time it.

    The query profile is built once and reused for every candidate.
    """
    method, task, query_id, cand_ids, rep = job
    cfg, seqs = _cfgs[method], _seqs[method]
    scores, errors = [], []
    status = "ok"
    profile_time = 0.0

    start = time.perf_counter()
    try:
        query = seqs[query_id]
        profile = sw.make_profile(query, cfg)
        profile_time = time.perf_counter() - start
    except Exception as e:
        # if the query itself is bad, every candidate fails
        status = "error"
        for c in cand_ids:
            errors.append((task, c, method, type(e).__name__, str(e)))
            scores.append((task, c, float("nan"), "error"))

    align_start = time.perf_counter()
    if status == "ok":
        for c in cand_ids:
            try:
                s = float(sw.sw_profile_score(profile, seqs[c], cfg))
                scores.append((task, c, s, "ok"))
            except Exception as e:
                status = "error"
                errors.append((task, c, method, type(e).__name__, str(e)))
                scores.append((task, c, float("nan"), "error"))
    end = time.perf_counter()

    timing = {
        "task_id": task, "method_id": method, "repeat": rep,
        "preprocess_ms": 1000 * profile_time,
        "feature_ms": 0.0,
        "score_ms": 1000 * (end - align_start),
        "select_ms": 0.0,
        "total_ms": 1000 * (end - start),
        "n_candidates": len(cand_ids), "status": status,
    }
    return method, scores, timing, errors


def load_tasks(data, split):
    """Candidates of one split, with the query gene of each task."""
    cands = pd.read_csv(tsv_path(data / "candidates.tsv"), sep="\t", dtype=str,
                        usecols=["task_id", "query_uid", "candidate_gene_id"])  # not the answer
    queries = pd.read_csv(data / "queries.tsv", sep="\t", dtype=str)
    cands = cands.merge(queries[["query_uid", "query_gene_id", "species_pair", "split"]],
                        on="query_uid", how="left", validate="many_to_one")
    if split != "all":
        cands = cands[cands.split == split]
    return cands


def git_commit():
    """Current commit, saved with the run."""
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def cpu_model():
    """Processor name, saved with the run."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="benchmark folder, e.g. data/random_6")
    ap.add_argument("--config", default=str(ROOT / "configs" / "alignment.yaml"))
    ap.add_argument("--split", default="all", choices=["validation", "test", "all"])
    ap.add_argument("--methods", nargs="+", default=None, help="default: all methods in the config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=1, help="timed repeats per task")
    ap.add_argument("--warmup", type=int, default=0, help="untimed warm-up tasks per method")
    ap.add_argument("--run-tag", default=None, help="suffix for run_id (default: today's date)")
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} already has files in it; choose another --out folder")
    out.mkdir(parents=True, exist_ok=True)

    conf = yaml.safe_load(open(args.config))
    methods = args.methods or list(conf["methods"])
    cfgs = {m: sw.config_from_dict(m, conf["methods"][m]) for m in methods}
    cache_mode = conf.get("timing", {}).get("cache_mode", "cold")
    warmup, repeats = args.warmup, args.repeats

    version = json.loads((data / "manifest.json").read_text())["version"]
    cands = load_tasks(data, args.split)

    by_rep = {}
    for m in methods:
        rep = conf["methods"][m]["representation"]
        if rep not in by_rep:
            by_rep[rep] = read_fasta(sequence_file(data, FASTA[rep]))
    seqs = {m: by_rep[conf["methods"][m]["representation"]] for m in methods}

    tag = args.run_tag or datetime.now().strftime("%Y-%m-%d")
    run_ids = {m: f"{m}-{args.split}-{tag}" for m in methods}

    tasks = [(t, g.query_gene_id.iloc[0], list(g.candidate_gene_id))
             for t, g in cands.groupby("task_id", sort=False)]

    score_rows, timing_rows, error_rows = [], [], []
    t_start = time.perf_counter()
    init_worker(seqs, cfgs)
    for m in methods:
        for t, q, cs in tasks[:warmup]:
            score_task((m, t, q, cs, 0))
        for rep in range(1, repeats + 1):
            jobs = [(m, t, q, cs, rep) for t, q, cs in tasks]
            if args.workers > 1:
                with Pool(args.workers, initializer=init_worker, initargs=(seqs, cfgs)) as pool:
                    results = pool.map(score_task, jobs, chunksize=8)
            else:
                results = map(score_task, jobs)
            for method, scores, timing, errors in results:
                timing_rows.append({"run_id": run_ids[method], "cache_mode": cache_mode, **timing})
                if rep == 1:
                    score_rows += [(run_ids[method], version, t, c, method, s, st) for t, c, s, st in scores]
                    error_rows += errors
        print(f"{m}: {len(tasks)} tasks x {repeats} repeat(s) done "
              f"({time.perf_counter() - t_start:.1f}s elapsed)", flush=True)
    wall = time.perf_counter() - t_start

    pair_scores = pd.DataFrame(score_rows, columns=SCORE_COLS)
    pair_scores.to_csv(out / "pair_scores.tsv", sep="\t", index=False)
    pd.DataFrame(timing_rows, columns=TIMING_COLS).to_csv(out / "task_timings.tsv", sep="\t", index=False,
                                                         float_format="%.4f")
    pd.DataFrame(error_rows, columns=ERROR_COLS).to_csv(out / "errors.tsv", sep="\t", index=False)

    n_failed = int((pair_scores.status != "ok").sum())
    manifest = {
        "benchmark_version": version,
        "split": args.split,
        "methods": {m: conf["methods"][m] for m in methods},
        "command": "python " + " ".join(sys.argv),
        "code_commit": git_commit(),
        "versions": {"python": platform.python_version(), "parasail": parasail.__version__},
        "host": socket.gethostname(),
        "cpu_model": cpu_model(),
        "workers": args.workers,
        "repeats": repeats,
        "warmup_tasks": warmup,
        "date": datetime.now().isoformat(timespec="seconds"),
        "n_tasks": len(tasks),
        "n_failed_pairs": n_failed,
        "wall_seconds": round(wall, 2),
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {len(pair_scores)} scores ({n_failed} failed) for {len(tasks)} tasks to {out} in {wall:.1f}s")


if __name__ == "__main__":
    main()
