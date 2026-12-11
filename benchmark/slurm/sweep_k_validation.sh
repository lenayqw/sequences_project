#!/bin/bash
#SBATCH --job-name=sweep_k
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=results/random_6/sweep_k/slurm-%j.log
# Choose k on random_6 validation (MinHash at n=128). Runs share a node, so these timings are only indicative.
# Usage: PYTHON=/path/to/python sbatch benchmark/slurm/sweep_k_validation.sh
set -euo pipefail
PYTHON=${PYTHON:-python}
OUT=results/random_6/sweep_k
mkdir -p "$OUT"
jobs=()
for k in 5 7 9 11 15; do
  jobs+=("dna_jaccard dna_jaccard.k=$k k$k")
  jobs+=("dna_minhash dna_minhash.k=$k k${k}_n128")
done
for k in 2 3 4 5 7; do
  jobs+=("protein_jaccard protein_jaccard.k=$k k$k")
  jobs+=("protein_minhash protein_minhash.k=$k k${k}_n128")
done
run_one() {
  method=$1; override=$2; tag=$3
  dir=$OUT/${method}_${tag}
  [ -f "$dir/run_manifest.json" ] && { echo "skip $dir"; return 0; }
  rm -rf "$dir"
  n128=""; [[ $method == *minhash ]] && n128="$method.n=128"  # the sweep was run at n=128
  $PYTHON benchmark/scripts/run_sketch.py --data data/random_6 --config benchmark/configs/sketch.yaml \
    --split validation --methods "$method" --set "$override" $n128 --run-tag "$tag" --out "$dir" > "$dir.log" 2>&1
  $PYTHON benchmark/scripts/evaluate.py --data data/random_6 --split validation --runs "$dir" \
    --out "$OUT/eval_${method}_${tag}" >> "$dir.log" 2>&1
  echo "done $dir"
}
export -f run_one; export PYTHON OUT
printf '%s\n' "${jobs[@]}" | xargs -P ${PARALLEL:-10} -L 1 bash -c 'run_one $0 $1 $2'
