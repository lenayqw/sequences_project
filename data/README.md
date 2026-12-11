# Benchmark data

Each benchmark has its own folder with the queries and their candidates. The number in the name is the number of
candidates per query. The sequences are in `sequences/`, which all benchmarks share. Give a benchmark folder to a
script with `--data`, e.g. `--data data/random_6`. Installation and usage are in the [main README](../README.md).

| folder | benchmark | candidates per query | queries (validation / test) | other candidates |
|---|---|---|---|---|
| `random_6` | Random | 6 | 11,903 / 17,004 | random genes with nearly the same protein length as the query |
| `random_20` | Random | 20 | 11,903 / 17,004 | those of `random_6`, then the next closest genes in length |
| `random_100` | Random | 100 | 11,903 / 17,004 | same, more genes |
| `random_1000` | Random | 1,000 | 1,317 / 1,922 | same, more genes; at most 250 queries per species pair |
| `paralog_6` | Paralog-rich | 6 | 4,198 / 5,470 | 1-5 paralogs, the rest from `random_6` |
| `paralog_1000` | Paralog-rich | 1,000 | 1,317 / 1,922 | all paralogs, then as in `random_1000` |
| `toy` | not in the report | 20 | 42 / 42 | 3 random queries of `random_20` per species pair and split, for trying out the scripts |

Random candidates are never from the gene family (root HOG in OMA) of the query or its ortholog. Paralogs are genes
from these families that are not orthologs of the query.

Each smaller random pool is contained in the larger ones. All folders share the split of `random_6`. Related queries
(same gene or same gene family) are always in the same split.

## Files

In each benchmark folder:

| file | content |
|---|---|
| `queries.tsv` | one row per query: `query_uid, query_gene_id, target_species_id, species_pair, split, group_key` |
| `candidates.tsv.gz` | the candidates of each query; `is_ortholog` is 1 for the true ortholog and is only used in the evaluation |
| `manifest.json` | settings of `build_benchmark.py`, counts and checksums |

In `sequences/`:

| file | content |
|---|---|
| `dna.fasta.gz` | coding DNA without the stop codon |
| `protein.fasta.gz` | protein sequences |
| `structure_3di.fasta.gz` | 3Di structure strings predicted by ProstT5, one letter per residue |
| `genes.tsv` | species, lengths, genetic code, OMA gene family and 3Di confidence of each gene |

`toy/` has its own small copies of these files. The scripts read the `.gz` files directly.

The benchmarks used to have other names, which are still in the saved results (`benchmark_version`, commands) and as
`version` in `manifest.json`: `v2` is `random_6`, `v2_k020` is `random_20`, `v2_k100` is `random_100`, `v2_k1000` is
`random_1000`, `v2_hard` is `paralog_6` and `v2_k1000_hard` is `paralog_1000`.

## Where the data comes from

Genes and orthologs are from the [OMA database](https://omabrowser.org), release All.May2026. We use 1:1 orthologs
between main isoforms. A gene is kept if its coding sequence has only A/C/G/T, is 300-10,000 bases long, has a start
and a stop codon and no stop codon in between, and translates to the OMA protein. Genes whose 3Di prediction has a
mean confidence below 50 (out of 100) are removed; these are mostly disordered proteins.

## Species pairs in `random_6`

| query → target | validation | test |
|---|---|---|
| human → mouse | 1,836 | 2,709 |
| human → chicken | 1,857 | 2,698 |
| human → zebrafish | 1,946 | 2,675 |
| human → fruit fly | 1,235 | 1,693 |
| human → *C. elegans* | 1,027 | 1,438 |
| human → *Dictyostelium* | 674 | 946 |
| human → yeast | 440 | 572 |
| human → *Arabidopsis* | 567 | 719 |
| human → *E. coli* | 88 | 151 |
| *E. coli* → *Salmonella* | 1,130 | 1,676 |
| *E. coli* → *Pseudomonas* | 540 | 855 |
| *E. coli* → *B. subtilis* | 303 | 493 |
| *E. coli* → *M. tuberculosis* | 182 | 243 |
| *E. coli* → *M. jannaschii* (not in the 1,000-candidate sets) | 78 | 136 |

## Limitations

- OMA predicts orthologs from protein sequences, which may favour protein-based methods.
- Only 1:1 orthologs are included, and "not an ortholog" means "not listed as one by OMA".
- For 8% of the queries OMA puts the query and its ortholog in different gene families. Neither family is used for
  the random candidates.

## How the benchmarks were made

You do not need this to reproduce our results. Downloading from OMA can take hours, and predicting 3Di sequences is only
practical on a GPU.

```bash
python benchmark/data_curation/fetch_oma.py         # 1. download orthologs and genes from OMA
python benchmark/data_curation/find_paralogs.py     # 2. find paralogs of the queries and download them

pip install -r requirements-3di.txt
mkdir -p tools/prostt5
curl -L -o tools/prostt5/model.pt https://github.com/mheinzinger/ProstT5/raw/main/cnn_chkpnt/model.pt
python benchmark/structure_3di/predict_3di.py       # 3. predict the 3Di sequences

python benchmark/data_curation/build_benchmark.py --out new_data/random_6 --candidates 6    # 4. choose the candidates
```

This also writes the sequences to `new_data/sequences`. All six benchmarks were made with step 4, using these
parameters:

| folder | parameters of `build_benchmark.py` |
|---|---|
| `random_6` | `--candidates 6` |
| `random_20` | `--candidates 20` |
| `random_100` | `--candidates 100` |
| `random_1000` | `--candidates 1000 --max-queries 250` |
| `paralog_6` | `--candidates 6 --negatives hard` |
| `paralog_1000` | `--candidates 1000 --max-queries 250 --negatives realistic` |

`hard` puts paralogs first and keeps only queries that have one. `realistic` puts paralogs first and keeps all queries.

A new download will not give exactly our queries: OMA is updated regularly, and we collected our genes in several
rounds. With our original download, step 4 gives the same benchmarks as in this folder. Repeating step 3 for one
species on another GPU changed about 1 in 7,000 3Di letters. To try steps 1 and 2 on a small
scale, add `--pairs ECOLI_SALTY` to both and `--n-orthologs 100` to step 1.
