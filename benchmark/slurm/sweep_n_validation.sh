#!/bin/bash
#SBATCH --job-name=sweep_n
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=results/random_6/sweep_n/slurm-%j.log
# Choose the sketch size n on random_6 validation at the chosen k (DNA 9, protein 4). Timings are only indicative.
# Usage: PYTHON=/path/to/python [PARALLEL=4] sbatch|bash benchmark/slurm/sweep_n_validation.sh
set -euo pipefail
PYTHON=${PYTHON:-python}
OUT=results/random_6/sweep_n
mkdir -p "$OUT"
jobs=()
for n in 32 64 128 256 512 1024; do
  jobs+=("dna_minhash dna_minhash.k=9 dna_minhash.n=$n k9_n$n")
  jobs+=("protein_minhash protein_minhash.k=4 protein_minhash.n=$n k4_n$n")
done
run_one() {
  method=$1; override_k=$2; override_n=$3; tag=$4
  dir=$OUT/${method}_${tag}
  [ -f "$dir/run_manifest.json" ] && { echo "skip $dir"; return 0; }
  rm -rf "$dir"
  $PYTHON benchmark/scripts/run_sketch.py --data data/random_6 --config benchmark/configs/sketch.yaml \
    --split validation --methods "$method" --set "$override_k" "$override_n" --run-tag "$tag" --out "$dir" > "$dir.log" 2>&1
  $PYTHON benchmark/scripts/evaluate.py --data data/random_6 --split validation --runs "$dir" \
    --out "$OUT/eval_${method}_${tag}" >> "$dir.log" 2>&1
  echo "done $dir"
}
export -f run_one; export PYTHON OUT
printf '%s\n' "${jobs[@]}" | xargs -P ${PARALLEL:-10} -L 1 bash -c 'run_one $0 $1 $2 $3'
