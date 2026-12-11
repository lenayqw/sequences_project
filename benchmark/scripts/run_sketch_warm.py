"""MinHash and k-mer Jaccard with candidate features built once per species, to measure the time."""
import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

from run_sketch import add_common_arguments, method_params, timed, write_run

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data.files import read_fasta, sequence_file  # noqa: E402
from sketch.batched import BatchedIndex  # noqa: E402
from sketch.io_utils import load_tasks, new_out_dir, read_tsv, run_info  # noqa: E402
from sketch.scoring import METHODS, build_feature, score_with_index  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--batched", action="store_true", help="compare all candidates in one numpy pass (MinHash only)")
    parser.add_argument("--check-against", type=Path, help="cold run folder; scores must match it")
    args = parser.parse_args()

    params = method_params(args.config, args.methods)
    if args.batched and any(METHODS[m][1] != "minhash" for m in params):
        parser.error("--batched works for MinHash methods only")
    new_out_dir(args.out)
    info = run_info(args.data)
    tasks = load_tasks(args.data, args.split)
    fasta = {name: read_fasta(sequence_file(args.data, f"{name}.fasta")) for name in ("dna", "protein")}
    species_of = {row["gene_id"]: row["species_id"] for row in read_tsv(sequence_file(args.data, "genes.tsv"))}
    by_target = defaultdict(list)
    for task in tasks:
        by_target[species_of[task["candidate_ids"][0]]].append(task)
    cache_mode = "warm_batched" if args.batched else "warm"

    results, index_rows = [], []
    for method_id in params:
        sequences = fasta[METHODS[method_id][0]]
        run_id = "-".join([method_id, args.split, cache_mode.replace("_", "-")] + ([args.run_tag] if args.run_tag else []))
        method_results = []
        for number, (target, target_tasks) in enumerate(by_target.items()):
            start = time.perf_counter()
            genes = sorted({c for task in target_tasks for c in task["candidate_ids"]})
            index = {gene: build_feature(sequences[gene], method_id, params[method_id]) for gene in genes}
            if args.batched:
                index = BatchedIndex(index, params[method_id]["n"])
            index_rows.append([run_id, method_id, target, len(genes), round(1000 * (time.perf_counter() - start), 3)])

            def one(task):
                return timed(lambda: score_with_index(method_id, sequences[task["query_gene_id"]],
                                                      task["candidate_ids"], index, params[method_id]))

            if number == 0:
                for task in target_tasks[:args.warmup]:
                    one(task)
            method_results += [(task, r, one(task)) for r in range(1, args.repeats + 1) for task in target_tasks]
        results.append((method_id, run_id, method_results))
        print(method_id, cache_mode, "done:", len(tasks), "tasks", flush=True)

    write_run(args, info, params, cache_mode, results, index_rows,
              extra={"index_build_ms_total": sum(row[4] for row in index_rows)}, cold_dir=args.check_against)


if __name__ == "__main__":
    main()
