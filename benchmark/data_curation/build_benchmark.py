#!/usr/bin/env python
"""Step 4: choose the candidate genes of every query and write a benchmark folder.

Every query gets its ortholog and --candidates minus 1 other genes of the target species ("negatives").
All benchmarks are made by this script; only the parameters differ:

  python benchmark/data_curation/build_benchmark.py --out data/random_6     --candidates 6
  python benchmark/data_curation/build_benchmark.py --out data/random_20    --candidates 20
  python benchmark/data_curation/build_benchmark.py --out data/random_100   --candidates 100
  python benchmark/data_curation/build_benchmark.py --out data/random_1000  --candidates 1000 --max-queries 250
  python benchmark/data_curation/build_benchmark.py --out data/paralog_6    --candidates 6 --negatives hard
  python benchmark/data_curation/build_benchmark.py --out data/paralog_1000 --candidates 1000 \\
      --max-queries 250 --negatives realistic

--negatives
  random      unrelated genes: first 5 random genes of about the query's length, then the closest in length
  hard        paralogs first, then as in random; only queries that have a paralog
  realistic   the same for all queries, also those without a paralog

The sequences go to the folder `sequences` next to --out, which all benchmarks share. A smaller random benchmark
is always contained in the larger ones. To check an existing folder:

  python benchmark/data_curation/build_benchmark.py --check data/random_6
"""
import argparse
import bisect
import hashlib
import json
import random
import sys
from pathlib import Path

import pandas as pd
from Bio.Seq import Seq

from fetch_oma import CLEAN, PAIRS, PROKARYOTES, SPECIES_PAIRS, STOP_CODONS
from find_paralogs import group_by_family, load_families, relatives
from data.files import read_fasta, sequence_file, sha256_file, tsv_path, write_fasta  # in benchmark/src

SEED = 42
N_RANDOM = 5                                         # negatives drawn at random; the others are the closest in length
LENGTH_TOLERANCES = [0.01, 0.02, 0.05, 0.10, 0.20]   # tried in this order until there are enough genes
MIN_3DI_CONFIDENCE = 50                              # genes with a less confident 3Di prediction are not used
VALIDATION_FRACTION = 0.4


def stable_hash(*parts):
    """Hash to an integer that is the same on every machine (Python's hash() is not)."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16], 16)


def load_genes():
    """Return DNA (without stop codon), protein, 3Di and 3Di confidence of all usable genes."""
    dna, protein, structure, confidence = {}, {}, {}, {}
    for path in sorted(CLEAN.glob("*.pep.fa")):
        species = path.name.split(".")[0]
        protein.update(read_fasta(path))
        dna.update({gene: cds.upper()[:-3] for gene, cds in read_fasta(CLEAN / f"{species}.cds.fa").items()})
        structure.update(read_fasta(CLEAN / f"{species}.3di.fa"))
        table = pd.read_csv(CLEAN / f"{species}.3di_conf.tsv", sep="\t")
        confidence.update(zip(table.omaid, table.mean_confidence))
    usable = [gene for gene in sorted(structure) if confidence.get(gene, 0) >= MIN_3DI_CONFIDENCE]
    return pd.DataFrame(dict(dna=pd.Series(dna), protein=pd.Series(protein), structure=pd.Series(structure),
                             confidence=pd.Series(confidence))).loc[usable]


def random_genes(query, excluded, pool, length):
    """Five random unrelated genes whose length is as close to the query's as possible.

    `pool` is sorted by length. Returns None if there are not enough genes at the loosest tolerance.
    """
    for tolerance in LENGTH_TOLERANCES:
        start = bisect.bisect_left(pool, length[query] * (1 - tolerance), key=length.get)
        stop = bisect.bisect_right(pool, length[query] * (1 + tolerance), key=length.get)
        eligible = [gene for gene in pool[start:stop] if gene not in excluded]
        if len(eligible) >= N_RANDOM:
            return random.Random(stable_hash(SEED, query, pool[0][:5])).sample(eligible, N_RANDOM)
    return None


def closest_in_length(query, genes, n, length):
    """The n genes closest in length to the query. Ties are ordered by a hash."""
    if n <= 0 or not genes:
        return []
    difference = {gene: abs(length[gene] - length[query]) for gene in genes}
    largest = sorted(difference.values())[:n][-1]
    close = [gene for gene in genes if difference[gene] <= largest]
    return sorted(close, key=lambda gene: (difference[gene], stable_hash(SEED, query, gene)))[:n]


def choose_candidates(pair, usable, length, family, orthologs, args):
    """Choose the negatives of all queries of a species pair.

    Returns all usable queries of the pair, with negatives=None for those that are not in this benchmark.
    They are still needed to assign the splits, which are the same in every benchmark.
    """
    target = pair.split("_")[1]
    n_negatives = args.candidates - 1
    pool = sorted((gene for gene in usable if gene.startswith(target)), key=lambda gene: (length[gene], gene))
    members = group_by_family(pool, family)
    queries = []
    for query, ortholog in pd.read_csv(PAIRS / f"{pair}.tsv", sep="\t").itertuples(index=False):
        if query not in usable or ortholog not in usable:
            continue
        known_orthologs = orthologs[query] | {ortholog}
        related = relatives(query, ortholog, family, members)
        excluded = related | known_orthologs
        chosen = random_genes(query, excluded, pool, length)
        if chosen is None:
            continue
        paralogs = related - known_orthologs
        queries.append(dict(query_uid=f"{query}__{target}", query_gene_id=query, target_species_id=target,
                            species_pair=pair, ortholog=ortholog, negatives=None))
        n_unrelated = len(pool) - len(excluded.intersection(pool))
        if n_unrelated < n_negatives or (args.negatives == "hard" and not paralogs):
            continue
        if args.negatives != "random" or n_negatives > N_RANDOM:
            chosen = sorted(chosen)
        if args.negatives != "random":
            chosen = closest_in_length(query, paralogs, n_negatives, length) + chosen
        queries[-1].update(negatives=chosen[:n_negatives], excluded=excluded)

    included = [query for query in queries if query["negatives"]]
    if args.max_queries:
        included.sort(key=lambda query: stable_hash(SEED, "subset", query["query_uid"]))
        for query in included[args.max_queries:]:
            query["negatives"] = None
        included = included[:args.max_queries]
    for query in included:
        n_missing = n_negatives - len(query["negatives"])
        if n_missing:
            unrelated = set(pool) - query["excluded"] - set(query["negatives"])
            query["negatives"] += closest_in_length(query["query_gene_id"], unrelated, n_missing, length)
    print(f"{pair}: {len(included)} queries", flush=True)
    return [{key: value for key, value in query.items() if key != "excluded"} for query in queries]


def assign_splits(queries, family):
    """Add `group_key` and `split` so that related queries never end up in different splits.

    Queries are linked when they share a gene or a gene family. Each connected group goes to validation
    or test as a whole, decided by a hash of the group.
    """
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for uid, query, ortholog in zip(queries.query_uid, queries.query_gene_id, queries.ortholog):
        links = [f"g:{query}", f"g:{ortholog}"]
        links += [f"h:{family[gene]}" for gene in (query, ortholog) if family.get(gene)]
        for link in links:
            a, b = find(f"q:{uid}"), find(link)
            if a != b:
                parent[max(a, b)] = min(a, b)

    groups = [hashlib.sha256(find(f"q:{uid}").encode()).hexdigest()[:12] for uid in queries.query_uid]
    queries["group_key"] = [f"grp_{group}" for group in groups]
    queries["split"] = ["validation" if stable_hash(SEED, group) / 16 ** 16 < VALIDATION_FRACTION else "test"
                        for group in queries.group_key]


def candidate_table(queries, args):
    """One row per query and candidate, with the candidates in random order."""
    rows = []
    for uid, ortholog, negatives in zip(queries.query_uid, queries.ortholog, queries.negatives):
        candidates = [ortholog] + negatives
        random.Random(stable_hash(SEED, uid)).shuffle(candidates)
        for gene in candidates:
            rows.append(dict(task_id=f"{uid}__{args.negatives}__k{args.candidates:03d}", query_uid=uid,
                             pool_size=args.candidates, negative_mode=args.negatives, candidate_gene_id=gene,
                             is_ortholog=int(gene == ortholog)))
    return pd.DataFrame(rows)


def gene_table(genes, family):
    """One row per gene with its lengths, genetic code, gene family and 3Di confidence."""
    species = genes.index.str[:5]
    return pd.DataFrame(dict(
        gene_id=genes.index, species_id=species, length_nt=genes.dna.str.len().values,
        length_aa=genes.protein.str.len().values,
        genetic_code=[11 if name in PROKARYOTES else 1 for name in species],
        ortholog_group_id=[family.get(gene) or "" for gene in genes.index],
        structure_3di_confidence=genes.confidence.astype(int).values))


def add_sequences(folder, genes, family):
    """Add genes to the shared sequence files."""
    folder.mkdir(parents=True, exist_ok=True)
    for column, name in (("dna", "dna"), ("protein", "protein"), ("structure", "structure_3di")):
        path, new = folder / f"{name}.fasta.gz", genes[column].to_dict()
        old = read_fasta(path) if path.exists() else {}
        if any(old.get(gene, sequence) != sequence for gene, sequence in new.items()):
            sys.exit(f"error: {path} has other sequences for the same genes; choose an --out in a new folder")
        write_fasta(path, {**old, **new})
    table, path = gene_table(genes, family), folder / "genes.tsv"
    if path.exists():
        table = pd.concat([pd.read_csv(path, sep="\t", keep_default_na=False), table])
    table.drop_duplicates("gene_id").sort_values("gene_id").to_csv(path, sep="\t", index=False)


def build(args):
    """Build a benchmark and write it to args.out."""
    genes = load_genes()
    length = genes.protein.str.len().to_dict()
    family, orthologs = load_families(args.pairs)
    queries = pd.DataFrame([query for pair in args.pairs
                            for query in choose_candidates(pair, set(genes.index), length, family, orthologs, args)])
    assign_splits(queries, family)
    queries = queries[queries.negatives.notna()]
    candidates = candidate_table(queries, args)
    genes = genes.loc[sorted(set(queries.query_gene_id) | set(candidates.candidate_gene_id))]

    add_sequences(args.out.parent / "sequences", genes, family)
    args.out.mkdir(parents=True, exist_ok=True)
    queries[["query_uid", "query_gene_id", "target_species_id", "species_pair", "split", "group_key"]].to_csv(
        args.out / "queries.tsv", sep="\t", index=False)
    candidates.to_csv(args.out / "candidates.tsv.gz", sep="\t", index=False)
    (args.out / "manifest.json").write_text(json.dumps(dict(
        version=args.out.name,
        settings=dict(candidates=args.candidates, negatives=args.negatives, max_queries=args.max_queries, seed=SEED),
        counts=dict(queries=queries.split.value_counts().to_dict(), genes=len(genes)),
        files={name: sha256_file(args.out / name) for name in ("candidates.tsv", "queries.tsv")}), indent=2) + "\n")


def encodes(dna, protein, prokaryote):
    """True if the DNA translates to the protein. Prokaryotes may start with GTG or TTG, which are read as
    Met, so their first residue is not compared."""
    translated = str(Seq(dna).translate(table=11 if prokaryote else 1))
    return translated[1:] == protein[1:] if prokaryote else translated == protein


def check(folder):
    """Check a benchmark folder and return {rule: True or False}."""
    genes, queries, candidates = (
        pd.read_csv(tsv_path(path), sep="\t", dtype={"split": str})
        for path in (sequence_file(folder, "genes.tsv"), folder / "queries.tsv", folder / "candidates.tsv"))
    dna, protein, structure = (
        read_fasta(sequence_file(folder, name)) for name in ("dna.fasta", "protein.fasta", "structure_3di.fasta"))
    ids = set(candidates.candidate_gene_id) | set(queries.query_gene_id)
    tasks = candidates.groupby("task_id")
    query = candidates[["query_uid"]].merge(queries, on="query_uid", how="left")
    return {
        "genes and queries are listed once": genes.gene_id.is_unique and queries.query_uid.is_unique,
        "no candidate is listed twice": not candidates.duplicated(["task_id", "candidate_gene_id"]).any(),
        "every query has one ortholog": (tasks.is_ortholog.sum() == 1).all()
        and set(candidates.query_uid) == set(queries.query_uid) and len(tasks) == len(queries),
        "every query has all its candidates": (tasks.size() == tasks.pool_size.first()).all(),
        "candidates are from the target species":
            (candidates.candidate_gene_id.str[:5] == query.target_species_id).all(),
        "every gene has DNA, protein and 3Di":
            ids <= set(dna) & set(protein) & set(structure) & set(genes.gene_id),
        "DNA, protein and 3Di have matching lengths":
            all(len(dna[gene]) == 3 * len(protein[gene]) == 3 * len(structure[gene]) for gene in ids),
        "DNA is A/C/G/T without a stop codon at the end":
            all(set(dna[gene]) <= set("ACGT") and dna[gene][-3:] not in STOP_CODONS for gene in ids),
        "DNA translates to the protein":
            all(encodes(dna[gene], protein[gene], gene[:5] in PROKARYOTES) for gene in ids),
        "related queries are in the same split": set(queries.split) <= {"validation", "test"}
        and (queries.groupby("group_key").split.nunique() == 1).all(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="folder to write the benchmark to")
    action.add_argument("--check", type=Path, help="check this benchmark folder instead of building one")
    parser.add_argument("--candidates", type=int, default=6, help="candidates per query, including the ortholog")
    parser.add_argument("--negatives", choices=["random", "hard", "realistic"], default="random")
    parser.add_argument("--max-queries", type=int, help="most queries per species pair (default: all)")
    parser.add_argument("--pairs", nargs="+", default=SPECIES_PAIRS, metavar="A_B",
                        help="species pairs to include (default: all 14)")
    args = parser.parse_args()
    if args.out:
        if args.out.exists() and any(args.out.iterdir()):
            parser.error(f"{args.out} already has files in it; choose another folder")
        missing = [pair for pair in args.pairs if not (PAIRS / f"{pair}.tsv").exists()]
        if missing:
            parser.error(f"data/pairs has no file for {', '.join(missing)}; run fetch_oma.py first")
        if not any(CLEAN.glob("*.3di.fa")):
            parser.error("data/clean has no 3Di sequences; run predict_3di.py first")
        build(args)

    folder = args.out or args.check
    failed = [rule for rule, passed in check(folder).items() if not passed]
    if failed:
        sys.exit(f"error: {folder} breaks these rules: {'; '.join(failed)}")
    print(f"{folder}: all checks passed")


if __name__ == "__main__":
    main()
