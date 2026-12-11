"""Score a benchmark with exact k-mer Jaccard and MinHash, building everything inside each task."""
import argparse
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data.files import read_fasta, sequence_file  # noqa: E402
from sketch.io_utils import (INDEX_COLUMNS, PAIR_COLUMNS, TIMING_COLUMNS, benchmark_version,  # noqa: E402
                             load_tasks, new_out_dir, read_tsv, run_info, write_json, write_tsv)
from sketch.scoring import METHODS, score_task  # noqa: E402


def add_common_arguments(parser):
    """Options shared with run_sketch_warm.py."""
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--split", default="validation", choices=["validation", "test", "all"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--methods", nargs="+", help="default: all methods in the config")
    parser.add_argument("--repeats", type=int, default=1, help="timing repeats; scores come from repeat 1")
    parser.add_argument("--warmup", type=int, default=1, help="untimed warm-up tasks per method")
    parser.add_argument("--run-tag", default="", help="suffix for the run_id")


def method_params(config_path, methods, overrides=()):
    """Method settings from the config, with --set applied."""
    config = yaml.safe_load(Path(config_path).read_text())
    params = {m: dict(config["methods"][m]) for m in methods or config["methods"]}
    for item in overrides:
        key, value = item.split("=", 1)
        method_id, name = key.split(".", 1)
        params[method_id][name] = int(value)  # k, n and seed are all integers
    return params


def timed(score):
    """Run a scoring function and add its total time."""
    start = time.perf_counter()
    result = score()
    result["total_ms"] = 1000 * (time.perf_counter() - start)
    return result


def compare_to_cold(pair_rows, cold_dir):
    """Warm and batched scores must equal the cold scores exactly."""
    cold = {(r["task_id"], r["candidate_gene_id"], r["method_id"]): r["score"]
            for r in read_tsv(Path(cold_dir) / "pair_scores.tsv")}
    keys = [(row[2], row[3], row[4]) for row in pair_rows]
    missing = sum(key not in cold for key in keys)
    mismatched = sum(key in cold and cold[key] != row[5] for key, row in zip(keys, pair_rows))
    return {"compared": len(pair_rows) - missing, "mismatched": mismatched, "missing": missing}


def write_run(args, info, params, cache_mode, results, index_rows=None, extra=None, cold_dir=None):
    """Write scores, timings and the manifest in the shared run format."""
    version = benchmark_version(args.data)
    pair_rows, timing_rows, runs = [], [], {}
    for method_id, run_id, method_results in results:
        runs[method_id] = {"run_id": run_id, "params": params[method_id]}
        for task, repeat, result in method_results:
            timing_rows.append([run_id, task["task_id"], method_id, repeat, round(result["preprocess_ms"], 4), 0.0,
                                round(result["score_ms"], 4), 0.0, round(result["total_ms"], 4), cache_mode,
                                len(task["candidate_ids"]), "ok"])
            if repeat == 1:
                pair_rows += [[run_id, version, task["task_id"], c, method_id, repr(score), "ok"]
                              for c, score in zip(task["candidate_ids"], result["scores"])]
    write_tsv(args.out / "pair_scores.tsv", PAIR_COLUMNS, pair_rows)
    write_tsv(args.out / "task_timings.tsv", TIMING_COLUMNS, timing_rows)
    if index_rows is not None:
        write_tsv(args.out / "index_build.tsv", INDEX_COLUMNS, index_rows)
    if cold_dir:
        info["parity_vs_cold"] = compare_to_cold(pair_rows, cold_dir)
        print("parity vs cold:", info["parity_vs_cold"])
    info.update({"split": args.split, "methods": runs, "config_file": str(args.config), "cache_mode": cache_mode,
                 "workers": 1,
                 "repeats": args.repeats, "warmup_tasks": args.warmup,
                 "query_count": len({task["task_id"] for _, _, rs in results for task, _, _ in rs}),
                 "timing_protocol": "preprocess_ms = building k-mer sets or sketches, score_ms = comparisons, "
                                    "total_ms = the whole task. Reading the FASTA files is not included.",
                 **(extra or {})})
    write_json(args.out / "run_manifest.json", info)
    print("wrote", len(pair_rows), "scores to", args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--set", dest="overrides", nargs="*", default=[], help="change k or n, e.g. dna_minhash.k=11")
    args = parser.parse_args()

    params = method_params(args.config, args.methods, args.overrides)
    new_out_dir(args.out)
    info = run_info(args.data)
    tasks = load_tasks(args.data, args.split)
    fasta = {name: read_fasta(sequence_file(args.data, f"{name}.fasta")) for name in ("dna", "protein")}

    results = []
    for method_id in params:
        sequences = fasta[METHODS[method_id][0]]

        def one(task):
            return timed(lambda: score_task(method_id, sequences[task["query_gene_id"]],
                                            [sequences[c] for c in task["candidate_ids"]], params[method_id]))

        for task in tasks[:args.warmup]:
            one(task)
        run_id = "-".join([method_id, args.split] + ([args.run_tag] if args.run_tag else []))
        results.append((method_id, run_id, [(task, r, one(task)) for r in range(1, args.repeats + 1) for task in tasks]))
        print(method_id, "done:", len(tasks), "tasks", flush=True)
    write_run(args, info, params, "cold", results, extra={"overrides": args.overrides})


if __name__ == "__main__":
    main()
