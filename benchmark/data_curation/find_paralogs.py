#!/usr/bin/env python
"""Step 2: find paralogs of the queries, and download their sequences.

A paralog of a query is a gene of the target species that is in the same gene family as the query or its
ortholog, but is not an ortholog of the query. Gene families are OMA's root hierarchical groups (HOGs).

  python benchmark/data_curation/find_paralogs.py

Adds the sequences to data/clean. build_benchmark.py uses the same functions to choose the negatives.
"""
import argparse
import random
from collections import defaultdict

import pandas as pd

from fetch_oma import PAIRS, SPECIES_PAIRS, all_orthologs, genome, one_to_one_orthologs, save_good_genes

MAX_PARALOGS = 9  # downloaded per query


def root_family(hog_id):
    """OMA group ids look like HOG:E0712345.1a.2b; the part before the first dot is the gene family."""
    return hog_id.split(".")[0] if hog_id else None


def load_families(species_pairs):
    """Return {gene: its gene family} and {query: all its known orthologs} from the OMA download."""
    family, orthologs = {}, defaultdict(set)
    for pair in species_pairs:
        for gene in genome(pair.split("_")[1]):
            family[gene["omaid"]] = root_family(gene["hog"])
    for pair in species_pairs:
        for relation in one_to_one_orthologs(pair):
            for gene in (relation["entry_1"], relation["entry_2"]):
                family.setdefault(gene["omaid"], root_family(gene.get("oma_hog_id")))
        for query, target, _ in all_orthologs(pair):
            orthologs[query].add(target)
    return family, orthologs


def group_by_family(genes, family):
    """Return {gene family: set of its genes}. Genes without a family are left out."""
    members = defaultdict(set)
    for gene in genes:
        if family.get(gene):
            members[family[gene]].add(gene)
    return members


def relatives(query, ortholog, family, members):
    """All genes in the gene family of the query or of its ortholog, including the orthologs."""
    return members.get(family.get(query), set()) | members.get(family.get(ortholog), set())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", nargs="+", default=SPECIES_PAIRS, metavar="A_B",
                        help="species pairs to process (default: all 14)")
    args = parser.parse_args()
    for pair in args.pairs:
        if not (PAIRS / f"{pair}.tsv").exists():
            parser.error(f"data/pairs/{pair}.tsv not found; run fetch_oma.py first")
    rng = random.Random(0)

    family, orthologs = load_families(args.pairs)
    for pair in args.pairs:
        members = group_by_family([gene["omaid"] for gene in genome(pair.split("_")[1]) if gene["main"]], family)
        wanted = set()
        for query, ortholog in pd.read_csv(PAIRS / f"{pair}.tsv", sep="\t").itertuples(index=False):
            paralogs = sorted(relatives(query, ortholog, family, members) - orthologs[query] - {ortholog})
            wanted.update(rng.sample(paralogs, min(MAX_PARALOGS, len(paralogs))))
        good = save_good_genes(wanted)
        print(f"{pair}: {len(good)} paralogs passed quality control", flush=True)


if __name__ == "__main__":
    main()
