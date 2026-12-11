#!/usr/bin/env python
"""Score candidates by comparing predicted 3Di structure strings.

  python benchmark/structure_3di/run_3di_methods.py --data data/toy --split test --out results/toy/structure

Methods (settings in structure_3di.yaml):
  3di_sw       Smith-Waterman with Foldseek's 3Di substitution matrix
  3di_jaccard  exact Jaccard similarity of the 3Di k-mer sets
  3di_minhash  MinHash estimate of the same similarity

The alignment and k-mer code is shared with the DNA and protein methods. Writes pair_scores.tsv.gz,
errors.tsv, run_manifest.json and, with a single worker, task_timings.tsv.gz. The time of a task covers
building the profile, k-mer sets or sketches and all comparisons, but not reading the files.
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import parasail
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alignment import sw  # noqa: E402
from data.files import read_fasta, sequence_file  # noqa: E402
from sketch.io_utils import (ERROR_COLUMNS, PAIR_COLUMNS, TIMING_COLUMNS, benchmark_version, load_tasks,  # noqa: E402
                             new_out_dir, run_info, write_json)
from sketch.kmers import exact_jaccard, kmer_set  # noqa: E402
from sketch.minhash import build_sketch, sketch_jaccard  # noqa: E402

STRUCTURE_METHODS = ["3di_sw", "3di_jaccard", "3di_minhash"]

# Filled by load_inputs once per process, so that sequences are not sent along with every task.
SEQUENCES = {}
ALIGNERS = {}
KMER_SETTINGS = {}


def load_inputs(data_dir, config):
    """Read the sequences and prepare the aligners. Runs once in every worker process."""
    structures = read_fasta(sequence_file(data_dir, "structure_3di.fasta"))
    SEQUENCES.update({gene: s.upper() for gene, s in structures.items()})
    settings = config["methods"]["3di_sw"]
    matrix = parasail.Matrix(str(Path(__file__).with_name(settings["matrix_file"])))
    ALIGNERS["3di_sw"] = sw.SWConfig("3di_sw", sw.PROTEIN_ALPHABET, settings["gap_open"], settings["gap_extend"],
                                     _matrix=matrix)
    KMER_SETTINGS.update({m: config["methods"][m] for m in ("3di_jaccard", "3di_minhash")})


def score_candidates(method, query, candidates):
    """Return the candidates' scores, the preparation time and the comparison time (ms)."""
    query, candidates = SEQUENCES[query], [SEQUENCES[gene] for gene in candidates]
    start = time.perf_counter()
    if method in ALIGNERS:
        aligner = ALIGNERS[method]
        profile = sw.make_profile(query, aligner)
        prepared = time.perf_counter()
        scores = [float(sw.sw_profile_score(profile, s, aligner)) for s in candidates]
    else:
        settings = KMER_SETTINGS[method]
        # 3Di uses the same 20 letters as proteins, so the protein k-mer code applies unchanged
        if method == "3di_jaccard":
            features = [kmer_set(s, "protein", settings["k"]) for s in [query] + candidates]
            similarity = exact_jaccard
        else:
            features = [build_sketch(s, "protein", settings["k"], settings["n"], settings["seed"])
                        for s in [query] + candidates]
            similarity = sketch_jaccard
        prepared = time.perf_counter()
        scores = [float(similarity(features[0], feature)) for feature in features[1:]]
    end = time.perf_counter()
    return scores, 1000 * (prepared - start), 1000 * (end - prepared)


def run_tasks(method, tasks, repeats):
    """Score a list of tasks. Scores are kept from the first repeat, times from all of them.

    A task that raises an error gets status "error" and the run goes on; evaluate.py counts it as wrong.
    """
    scores, timings, errors = [], [], []
    for task in tasks:
        task_id, candidates = task["task_id"], task["candidate_ids"]
        for repeat in range(1, repeats + 1):
            start = time.perf_counter()
            try:
                values, prepare_ms, compare_ms = score_candidates(method, task["query_gene_id"], candidates)
                status = "ok"
            except Exception as error:
                values, prepare_ms, compare_ms = [None] * len(candidates), 0.0, 0.0
                status = "error"
                if repeat == 1:
                    errors.append([task_id, "", method, type(error).__name__, str(error)[:200]])
            total_ms = 1000 * (time.perf_counter() - start)
            timings.append(dict(task_id=task_id, method_id=method, repeat=repeat,
                                preprocess_ms=round(prepare_ms, 4), feature_ms=0.0,
                                score_ms=round(compare_ms, 4), select_ms=0.0, total_ms=round(total_ms, 4),
                                cache_mode="cold", n_candidates=len(candidates), status=status))
            if repeat == 1:
                scores += [dict(task_id=task_id, candidate_gene_id=gene, method_id=method, score=value,
                                status=status) for gene, value in zip(candidates, values)]
    return scores, timings, errors


def load_config(args, parser):
    """Read the settings and apply --set, which is only allowed on the validation split."""
    config = yaml.safe_load(args.config.read_text())
    if args.split == "test" and args.overrides:
        parser.error("--set is only for tuning on the validation split")
    for override in args.overrides:
        try:
            key, value = override.split("=")
            method, name = key.split(".")
            config["methods"][method][name] = int(value)
        except (ValueError, KeyError):
            parser.error(f"cannot apply --set {override}; expected something like 3di_jaccard.k=5")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path, help="benchmark folder, e.g. data/random_6")
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--methods", nargs="+", default=STRUCTURE_METHODS, choices=STRUCTURE_METHODS)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("structure_3di.yaml"))
    parser.add_argument("--set", nargs="*", default=[], dest="overrides",
                        help="change a setting on the validation split, e.g. 3di_jaccard.k=5")
    parser.add_argument("--repeats", type=int, default=1, help="how often to time each task")
    parser.add_argument("--warmup", type=int, default=0, help="tasks to run before timing starts")
    parser.add_argument("--workers", type=int, default=1, help="processes; with more than 1 no times are saved")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not (args.data / "manifest.json").exists():
        parser.error(f"{args.data} is not a benchmark folder (no manifest.json)")
    config = load_config(args, parser)
    version = benchmark_version(args.data)
    tasks = load_tasks(args.data, args.split)
    load_inputs(args.data, config)
    new_out_dir(args.out)

    start = time.time()
    scores, timings, errors = [], [], []
    for method in args.methods:
        run_id = f"{method}-{args.split}"
        run_tasks(method, tasks[:args.warmup], repeats=1)
        if args.workers > 1:
            parts = [(method, tasks[i::args.workers], args.repeats) for i in range(args.workers)]
            with Pool(args.workers, initializer=load_inputs, initargs=(args.data, config)) as pool:
                results = pool.starmap(run_tasks, parts)
        else:
            results = [run_tasks(method, tasks, args.repeats)]
        for part_scores, part_timings, part_errors in results:
            scores += [dict(row, run_id=run_id, benchmark_version=version) for row in part_scores]
            timings += [dict(row, run_id=run_id) for row in part_timings]
            errors += part_errors
        print(f"{method}: {len(tasks)} tasks done after {time.time() - start:.0f} s", flush=True)

    scores = pd.DataFrame(scores, columns=PAIR_COLUMNS)
    scores.to_csv(args.out / "pair_scores.tsv.gz", sep="\t", index=False)
    if args.workers == 1:
        pd.DataFrame(timings, columns=TIMING_COLUMNS).to_csv(args.out / "task_timings.tsv.gz", sep="\t", index=False)
    pd.DataFrame(errors, columns=ERROR_COLUMNS).to_csv(args.out / "errors.tsv", sep="\t", index=False)
    write_json(args.out / "run_manifest.json", dict(
        run_info(args.data), split=args.split, methods=args.methods, config=config, parasail=parasail.__version__,
        workers=args.workers, warmup_tasks=args.warmup, repeats=args.repeats, n_tasks=len(tasks),
        n_failed_pairs=int((scores.status != "ok").sum())))
    print(f"wrote {len(scores)} scores to {args.out}")


if __name__ == "__main__":
    main()
