"""The adaptive method: calibrate on validation (--mode calibrate), then run once on test (--mode infer)."""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adaptive.calibrate import (choose_operating_points, enumerate_policies, load_cache,  # noqa: E402
                                summarize_policy)
from adaptive.policy import run_policy  # noqa: E402
from alignment.scoring import score_task as align_task  # noqa: E402
from data.files import read_fasta, sequence_file  # noqa: E402
from sketch.batched import BatchedIndex  # noqa: E402
from sketch.io_utils import (INDEX_COLUMNS, PAIR_COLUMNS, TIMING_COLUMNS, benchmark_version,  # noqa: E402
                             load_tasks, new_out_dir, read_tsv, run_info, write_json, write_tsv)
from sketch.scoring import METHODS, build_feature, score_task, score_with_index  # noqa: E402

DECISION_FEATURES = ["dna_top_score", "dna_margin", "protein_top_score", "protein_margin"]


def parse_runs(items):
    """Turn method=folder arguments into a dictionary."""
    return dict(item.split("=", 1) for item in items)


def calibrate(args):
    """Replay every policy on validation and write a draft config."""
    run_dirs = parse_runs(args.baseline)
    out = new_out_dir(args.out)
    cache = load_cache(args.data, run_dirs, "validation")
    policies = enumerate_policies(cache)
    print("replaying", len(policies), "policies on", len(cache["task_ids"]), "validation tasks", flush=True)
    table = pd.DataFrame([summarize_policy(p, cache) for p in policies])
    table.to_csv(out / "calibration_all.tsv", sep="\t", index=False)
    points = choose_operating_points(table)
    points.to_csv(out / "operating_points.tsv", sep="\t", index=False)

    params = {}  # sketch settings, copied from the sketch runs' manifests
    for method_id in METHODS:
        if method_id in run_dirs:
            params[method_id] = json.loads((Path(run_dirs[method_id]) / "run_manifest.json").read_text()
                                           )["methods"][method_id]["params"]
    primary = points[points.primary].iloc[0]
    policy = json.loads(primary.policy_json)
    draft = {"status": "DRAFT from validation calibration; review, then save as benchmark/configs/selector_<benchmark>.yaml",
             "benchmark_version": cache["benchmark_version"], "policy_id": str(primary.policy_id),
             "operating_point": {"tolerance_top1": float(primary.tolerance),
                                 "validation_macro_top1": float(primary.macro_top1),
                                 "validation_est_mean_ms": float(primary.est_mean_ms),
                                 "best_fixed_policy": str(primary.best_fixed_policy),
                                 "best_fixed_macro_top1": float(primary.best_fixed_macro_top1)},
             "stages": policy["stages"], "fallback": policy["fallback"], "method_params": params,
             "baseline_runs": run_dirs, "calibration_dir": str(out)}
    (out / "selector_draft.yaml").write_text(yaml.safe_dump(draft, sort_keys=False))
    info = run_info(args.data)
    info.update({"mode": "calibrate", "split": "validation", "n_policies": len(policies),
                 "n_tasks": len(cache["task_ids"]), "baseline_runs": run_dirs,
                 "note": "Costs are replay estimates (sum of measured per-task times of the methods a policy "
                         "runs), not runtimes."})
    write_json(out / "calibration_manifest.json", info)
    print(points[["tolerance", "policy_id", "macro_top1", "est_mean_ms", "est_speedup_vs_best_fixed"]]
          .to_string(index=False))


def infer(args):
    """Run a frozen config, timing each task end to end."""
    config = yaml.safe_load(args.config.read_text())
    if config["status"].startswith("DRAFT"):
        sys.exit("the selector config is still a DRAFT; review it and set status: FROZEN first")
    version = benchmark_version(args.data)
    if config["benchmark_version"] != version:
        sys.exit(f"the selector was calibrated on {config['benchmark_version']}, but the data is {version}")
    policy = {"stages": config["stages"], "fallback": config["fallback"]}
    params = config["method_params"]

    out = new_out_dir(args.out)
    info = run_info(args.data)
    tasks = load_tasks(args.data, args.split)
    sequences = {name: read_fasta(sequence_file(args.data, f"{name}.fasta")) for name in ("dna", "protein")}
    run_id = "adaptive-" + args.split + ("-" + args.run_tag if args.run_tag else "")
    cache_mode = ("warm_batched" if args.batched else "warm") if args.warm else "cold"

    # Warm: the sketches of all candidate genes are built once and reused. Alignment is always cold.
    indexes, index_rows = {}, []
    if args.warm:
        genes = sorted({c for task in tasks for c in task["candidate_ids"]})
        for method_id in [s["method"] for s in policy["stages"]]:
            fasta = sequences[METHODS[method_id][0]]
            start = time.perf_counter()
            indexes[method_id] = {g: build_feature(fasta[g], method_id, params[method_id]) for g in genes}
            if args.batched:
                indexes[method_id] = BatchedIndex(indexes[method_id], params[method_id]["n"])
            index_rows.append([run_id, method_id, "all", len(genes), round(1000 * (time.perf_counter() - start), 3)])

    def scorer(task, times):
        # Called by run_policy for each method it needs; sketch time and alignment time are kept apart.
        def compute(method_id):
            fasta = sequences["dna" if method_id.startswith("dna") else "protein"]
            query, candidates = fasta[task["query_gene_id"]], task["candidate_ids"]
            start = time.perf_counter()
            if method_id in indexes:
                scores = score_with_index(method_id, query, candidates, indexes[method_id], params[method_id])
            elif method_id in METHODS:
                scores = score_task(method_id, query, [fasta[c] for c in candidates], params[method_id])
            else:
                scores = align_task(method_id, query, [fasta[c] for c in candidates], params.get(method_id, {}))
            times["score" if method_id not in METHODS else "feature"] += 1000 * (time.perf_counter() - start)
            return list(scores["scores"])
        return compute

    for task in tasks[:args.warmup]:
        run_policy(policy, task["candidate_ids"], scorer(task, {"feature": 0.0, "score": 0.0}))
    pair_rows, timing_rows, decision_rows = [], [], []
    for repeat in range(1, args.repeats + 1):
        for task in tasks:
            times = {"feature": 0.0, "score": 0.0}
            start = time.perf_counter()
            decision = run_policy(policy, task["candidate_ids"], scorer(task, times))
            total = 1000 * (time.perf_counter() - start)
            timing_rows.append([run_id, task["task_id"], "adaptive", repeat, 0.0, round(times["feature"], 4),
                                round(times["score"], 4), round(max(0.0, total - times["feature"] - times["score"]), 4),
                                round(total, 4), cache_mode, len(task["candidate_ids"]), "ok"])
            if repeat == 1:
                pair_rows += [[run_id, version, task["task_id"], c, "adaptive", repr(float(s)), "ok"]
                              for c, s in zip(task["candidate_ids"], decision["scores"])]
                features = [decision["features"][k] for k in DECISION_FEATURES]
                decision_rows.append([task["task_id"], decision["selected_method"]]
                                     + ["" if f is None else repr(float(f)) for f in features] + [decision["rule_id"]])

    write_tsv(out / "pair_scores.tsv", PAIR_COLUMNS, pair_rows)
    write_tsv(out / "task_timings.tsv", TIMING_COLUMNS, timing_rows)
    write_tsv(out / "decisions.tsv", ["task_id", "selected_method", *DECISION_FEATURES, "rule_id"], decision_rows)
    if args.warm:
        write_tsv(out / "index_build.tsv", INDEX_COLUMNS, index_rows)
    parity = check_parity(pair_rows, decision_rows, args.check_against) if args.check_against else None
    usage = dict(Counter(row[1] for row in decision_rows))
    info.update({"method_id": "adaptive", "run_id": run_id, "split": args.split, "config_file": str(args.config),
                 "policy": policy, "method_params": params, "workers": 1, "cache_mode": cache_mode,
                 "repeats": args.repeats, "warmup_tasks": args.warmup,
                 "index_build_ms_total": sum(row[4] for row in index_rows), "query_count": len(tasks),
                 "method_usage": usage, "parity_check": parity,
                 "timing_protocol": "total_ms = whole policy per task (sketch stages, decision, alignment). "
                                    "feature_ms = sketch stages, score_ms = alignment, select_ms = the rest. "
                                    "FASTA loading and the warm sketch index (index_build.tsv) are excluded."})
    write_json(out / "run_manifest.json", info)
    print("adaptive:", len(tasks), "tasks, usage", usage)


def check_parity(pair_rows, decision_rows, run_dirs):
    """Gate scores must equal the scores of the method it chose."""
    cached = {}
    for run_dir in run_dirs:
        for row in read_tsv(Path(run_dir) / "pair_scores.tsv"):
            cached[(row["method_id"], row["task_id"], row["candidate_gene_id"])] = float(row["score"])
    selected = {row[0]: row[1] for row in decision_rows}
    keys = [(selected[row[2]], row[2], row[3]) for row in pair_rows]
    missing = sum(key not in cached for key in keys)
    # NaN never equals anything, so a NaN score counts as a mismatch.
    mismatched = sum(key in cached and not cached[key] == float(row[5]) for key, row in zip(keys, pair_rows))
    result = {"compared_pairs": len(keys) - missing, "mismatched_pairs": mismatched, "not_in_cache": missing}
    print("parity check:", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["calibrate", "infer"])
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--baseline", nargs="+", help="calibrate: method_id=validation run folder")
    parser.add_argument("--config", type=Path, help="infer: frozen selector config")
    parser.add_argument("--split", default="test", choices=["validation", "test", "all"])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--run-tag", default="")
    parser.add_argument("--warm", action="store_true", help="build candidate sketches once, before the timed tasks")
    parser.add_argument("--batched", action="store_true", help="with --warm: batched MinHash comparison")
    parser.add_argument("--check-against", nargs="*", help="run folders of the fixed methods, to check the scores")
    args = parser.parse_args()
    if args.mode == "calibrate" and not args.baseline:
        parser.error("--mode calibrate needs --baseline")
    if args.mode == "infer" and not args.config:
        parser.error("--mode infer needs --config")
    if args.batched and not args.warm:
        parser.error("--batched needs --warm")
    calibrate(args) if args.mode == "calibrate" else infer(args)


if __name__ == "__main__":
    main()
