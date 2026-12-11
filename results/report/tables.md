# Test results

Made by `benchmark/scripts/make_report_tables.py` from the scores in `results/<benchmark>/final_runs/`.

## Top-1 accuracy (%) per benchmark

Mean over species pairs.

| method | Random, 6 candidates | Random, 20 candidates | Random, 100 candidates | Random, 1,000 candidates | Paralog-rich, 6 candidates | Paralog-rich, 1,000 candidates |
|---|---|---|---|---|---|---|
| Protein SW | 99.9 | 99.8 | 99.6 | 98.9 | 94.5 | 96.9 |
| DNA SW | 87.2 | 81.3 | 75.9 | 72.7 | 84.0 | 71.9 |
| 3Di SW | 99.9 | 99.7 | 99.0 | 97.5 | 87.7 | 93.8 |
| Protein Jaccard (exact) | 94.7 | 90.6 | 86.1 | 84.1 | 90.1 | 82.7 |
| Protein MinHash | 94.6 | 90.4 | 85.8 | 83.5 | 90.1 | 82.2 |
| DNA Jaccard (exact) | 63.3 | 53.5 | 44.9 | 40.4 | 63.2 | 39.8 |
| DNA MinHash | 59.3 | 46.8 | 37.6 | 33.4 | 58.3 | 32.7 |
| 3Di Jaccard (exact) | 99.5 | 99.0 | 97.6 | 95.2 | 86.3 | 92.1 |
| 3Di MinHash | 99.5 | 99.0 | 97.6 | 95.2 | 86.3 | 92.1 |
| Adaptive method | 99.9 | 99.8 | 99.6 | 98.0 | 94.3 | 95.7 |

## Top-1 accuracy (%) per species pair

Random negatives, 6 candidates.

| species pair | Protein SW | DNA SW | 3Di SW | Protein Jaccard (exact) | Protein MinHash | DNA Jaccard (exact) | DNA MinHash | 3Di Jaccard (exact) | 3Di MinHash | Adaptive method |
|---|---|---|---|---|---|---|---|---|---|---|
| HUMAN_MOUSE | 100.0 | 100.0 | 99.9 | 100.0 | 100.0 | 99.9 | 99.9 | 99.7 | 99.7 | 100.0 |
| HUMAN_CHICK | 100.0 | 99.9 | 99.9 | 99.8 | 99.7 | 97.9 | 96.5 | 99.6 | 99.6 | 100.0 |
| HUMAN_DANRE | 100.0 | 99.1 | 99.7 | 99.6 | 99.7 | 91.7 | 86.2 | 99.4 | 99.4 | 100.0 |
| HUMAN_DROME | 99.9 | 91.5 | 99.8 | 96.5 | 96.1 | 64.8 | 55.9 | 99.7 | 99.7 | 99.9 |
| HUMAN_CAEEL | 100.0 | 86.0 | 99.9 | 94.3 | 94.2 | 51.5 | 43.9 | 99.4 | 99.4 | 100.0 |
| HUMAN_DICDI | 100.0 | 80.3 | 100.0 | 91.4 | 91.0 | 46.6 | 41.1 | 99.4 | 99.4 | 100.0 |
| HUMAN_YEAST | 100.0 | 80.6 | 100.0 | 90.6 | 90.7 | 42.0 | 37.9 | 99.5 | 99.5 | 100.0 |
| HUMAN_ARATH | 100.0 | 81.6 | 99.7 | 90.4 | 90.4 | 48.0 | 46.6 | 99.2 | 99.2 | 100.0 |
| HUMAN_ECOLI | 100.0 | 77.5 | 100.0 | 90.1 | 90.7 | 49.0 | 39.1 | 98.7 | 98.7 | 100.0 |
| ECOLI_SALTY | 100.0 | 99.6 | 100.0 | 99.9 | 99.9 | 98.7 | 98.4 | 100.0 | 100.0 | 100.0 |
| ECOLI_PSEAE | 100.0 | 94.4 | 99.9 | 96.5 | 96.5 | 71.5 | 69.1 | 100.0 | 100.0 | 100.0 |
| ECOLI_BACSU | 100.0 | 84.2 | 100.0 | 93.3 | 93.3 | 51.5 | 46.7 | 100.0 | 100.0 | 100.0 |
| ECOLI_MYCTU | 100.0 | 86.8 | 100.0 | 96.7 | 95.9 | 49.4 | 46.5 | 100.0 | 100.0 | 100.0 |
| ECOLI_METJA | 99.3 | 58.8 | 99.3 | 86.0 | 86.8 | 23.5 | 22.8 | 99.3 | 99.3 | 99.3 |
| MACRO (mean over species pairs) | 99.9 | 87.2 | 99.9 | 94.7 | 94.6 | 63.3 | 59.3 | 99.5 | 99.5 | 99.9 |
| MICRO (all queries together) | 100.0 | 93.8 | 99.9 | 97.3 | 97.2 | 78.9 | 75.3 | 99.6 | 99.6 | 100.0 |

## Time per query (ms)

Mean over the test queries, one thread. The benchmarks were timed on different computers, so compare times only within
a column. The 3Di methods were timed on another computer and are left out.

| method | Random, 6 candidates | Random, 20 candidates | Random, 100 candidates | Random, 1,000 candidates | Paralog-rich, 6 candidates | Paralog-rich, 1,000 candidates |
|---|---|---|---|---|---|---|
| Adaptive method | 0.54 | 1.01 | 4.38 | 38.89 | 2.77 | 39.48 |
| Adaptive method (batched) |  | 0.86 | 2.19 | 17.21 |  | 17.54 |
| DNA Jaccard (exact) (built per query) | 4.12 | 14.87 | 75.19 | 710.95 | 13.36 | 783.93 |
| DNA MinHash (built per query) | 1.52 | 5.41 | 27.29 | 208.70 | 5.02 | 235.71 |
| DNA MinHash (precomputed) |  | 1.08 | 5.32 | 48.31 |  | 45.77 |
| DNA MinHash (precomputed, batched) |  | 0.83 | 1.86 | 10.00 |  | 13.36 |
| DNA SW | 2.27 | 5.16 | 25.66 | 162.92 | 9.42 | 198.08 |
| Protein Jaccard (exact) (built per query) | 0.60 | 2.18 | 11.60 | 137.78 | 2.50 | 125.13 |
| Protein MinHash (built per query) | 0.50 | 1.72 | 8.45 | 75.96 | 1.86 | 76.78 |
| Protein MinHash (precomputed) |  | 0.60 | 3.22 | 29.17 |  | 26.82 |
| Protein MinHash (precomputed, batched) |  | 0.64 | 1.19 | 5.81 |  | 8.07 |
| Protein SW | 0.55 | 1.23 | 5.37 | 41.92 | 2.94 | 41.68 |
