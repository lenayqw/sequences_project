# Benchmarking DNA, protein and structural representations for ortholog retrieval

Final project for EN.601.447/647 Computational Genomics, Fall 2026. Angela Ning, Lena Wang, Matt Wang.

Given a gene from one species, which gene in another species is its ortholog? We compare Smith-Waterman (SW) alignment
and MinHash on DNA, protein and predicted structure (3Di) sequences. We also test an adaptive method that runs MinHash
first and only aligns the queries MinHash is unsure about.

## Installation

You need Python 3.11 or newer and about 7 GB of free disk space. The data is part of the repository.

```bash
git clone https://github.com/lenayqw/sequences_project.git
cd sequences_project
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

If you prefer conda, run `conda env create -f environment.yml` and `conda activate ortholog-retrieval` instead of the
last three lines. Package versions are listed in `requirements.txt`.

All commands below are run from the top folder of the repository.

## Quick test on toy data

```bash
python benchmark/scripts/run_toy.py
```

This runs every method on 42 queries in `data/toy`, which takes about 10 seconds. The last line should be
`All methods give the expected accuracy.`

## Reproducing the figures and tables in the report

```bash
python benchmark/scripts/make_writeup_results.py --out results/check
```

This takes about a minute and uses our saved scores. `results/check` will contain Figure 1 (`method_benchmark.pdf`),
Figure 2 (`structure.pdf`), Figure 3 (`dna_rescue.pdf`), Table 1 (`table1_adaptive.tsv`), Table 2 (`table2_paired.tsv`)
and the numbers quoted in the text (`numbers.tsv`). Our own copies are in `results/report/writeup`.

Accuracy and runtime of all methods on all benchmarks are in [results/report/tables.md](results/report/tables.md). To
compute them again from the saved scores (3 minutes, 5 GB of memory):

```bash
python benchmark/scripts/make_report_tables.py --out results/check
```

## Running the methods

There are six benchmarks. In the random ones the wrong candidates are unrelated genes of similar length. In the
paralog-rich ones they include paralogs of the query. See [data/README.md](data/README.md) for how they were built.

| folder | benchmark | candidates per query | test queries |
|---|---|---|---|
| `data/random_6` | random | 6 | 17,004 |
| `data/random_20` | random | 20 | 17,004 |
| `data/random_100` | random | 100 | 17,004 |
| `data/random_1000` | random | 1,000 | 1,922 |
| `data/paralog_6` | paralog-rich | 6 | 5,470 |
| `data/paralog_1000` | paralog-rich | 1,000 | 1,922 |

To run everything on `data/random_6` (about 3 minutes):

```bash
python benchmark/scripts/run_alignment.py --data data/random_6 --split test --out results/rerun/alignment
python benchmark/scripts/run_sketch.py --data data/random_6 --split test --out results/rerun/minhash \
    --config benchmark/configs/sketch.yaml
python benchmark/structure_3di/run_3di_methods.py --data data/random_6 --split test --out results/rerun/structure
python benchmark/scripts/run_adaptive.py --mode infer --data data/random_6 --split test --out results/rerun/adaptive \
    --config benchmark/configs/selector_random_6.yaml
python benchmark/scripts/evaluate.py --data data/random_6 --split test --out results/rerun/evaluation \
    --runs results/rerun/alignment results/rerun/minhash results/rerun/structure results/rerun/adaptive
```

`evaluate.py` prints the accuracy per species pair. The MACRO rows are the averages we report; Top-1 should be 0.999
for protein SW, 0.872 for DNA SW, 0.946 for protein MinHash and 0.995 for 3Di MinHash.

For another benchmark, change the folder names and use the matching settings file for the adaptive method, e.g.
`--config benchmark/configs/selector_random_100.yaml --warm`. The benchmarks with 100 or 1,000 candidates take about an
hour each. Every script explains its options with `--help`.

### Parameters

| method | parameters |
|---|---|
| DNA SW | match 2, mismatch -3, gap open 5, gap extend 2 |
| protein SW | BLOSUM62, gap open 12, gap extend 1 |
| 3Di SW | Foldseek's 3Di matrix, gap open 10, gap extend 1 |
| MinHash | k = 9 (DNA) or 4 (protein, 3Di), 1,024 hashes, seed 42 |
| exact Jaccard | k = 11 (DNA) or 4 (protein, 3Di) |
| adaptive | protein MinHash, then protein SW if the best MinHash score is below a threshold |

With 6 candidates the adaptive method always runs protein SW, because nothing faster was accurate enough on the
validation queries. Its thresholds are in `benchmark/configs/selector*.yaml`.

Parameters can be changed with `--set`, for example to try a different k on the validation queries:

```bash
python benchmark/scripts/run_sketch.py --data data/random_6 --split validation --config benchmark/configs/sketch.yaml \
    --methods dna_minhash --set dna_minhash.k=7 --out results/random_6/try_k7
```

We first ran 3Di SW with gap open 11 and changed it to Foldseek's default of 10 after seeing the test results. This
changed Top-1 accuracy by at most 0.1 percentage points.

### Runtime measurements

Times are for one thread and the mean of three repeats (`--repeats 3`), after 10 warm-up queries for SW and 3Di and one
for MinHash and the adaptive method. Reading the FASTA files is not counted. With more than 6 candidates, the adaptive
method uses sketches of the target genes that were built beforehand (`--warm`); this takes 4-5 seconds per benchmark,
or 21-28 seconds with the faster `--batched` comparison, and is not counted either. The benchmarks were timed on
different computers, so times should only be compared within a benchmark.

## Project structure

```
data/
  sequences/                 DNA, protein and 3Di sequences of all genes
  random_*/, paralog_*/      queries and candidates of each benchmark
  toy/                       small data set for testing
benchmark/
  data_curation/
    fetch_oma.py             download orthologs and sequences from OMA
    find_paralogs.py         find paralogs of the queries
    build_benchmark.py       choose the candidates and write a benchmark folder
  structure_3di/
    predict_3di.py           predict 3Di sequences with ProstT5
    run_3di_methods.py       SW, MinHash and Jaccard on 3Di
  scripts/
    run_toy.py               test all methods on the toy data
    run_alignment.py         SW on DNA and protein
    run_sketch.py            MinHash and Jaccard on DNA and protein
    run_sketch_warm.py       the same with precomputed sketches, for timing
    run_adaptive.py          adaptive method
    analyze_confidence.py    accuracy as a function of the MinHash score
    evaluate.py              accuracy of one or more runs
    make_report_tables.py    accuracy and runtime on all benchmarks
    make_writeup_results.py  figures and tables of the report
  src/                       functions shared by the scripts
  configs/                   method parameters
  slurm/                     cluster jobs for choosing k and the sketch size
results/
  <benchmark>/final_runs/    saved scores and times of every method
  report/
    writeup/                 figures and tables of the report
    tables.md, *.tsv         accuracy and runtime on all benchmarks
    per_query/               rank of the true ortholog for every query
    confidence/              accuracy as a function of the MinHash score (data/random_6)
    sweeps/                  validation accuracy for other k and sketch sizes
```

## Troubleshooting

- `... not found`: run the command from the top folder of the repository.
- `... already has files in it`: choose another `--out` folder. Results are not overwritten.
- `the selector was calibrated on ...`: use the `selector` file that belongs to the benchmark.

## Data and software

Orthologs are from [OMA](https://omabrowser.org). 3Di sequences were predicted with
[ProstT5](https://github.com/mheinzinger/ProstT5) and are compared with the substitution matrix of
[Foldseek](https://github.com/steineggerlab/foldseek) (GPLv3). Alignment uses
[parasail](https://github.com/jeffdaily/parasail-python) and MinHash uses [sourmash](https://sourmash.readthedocs.io).
