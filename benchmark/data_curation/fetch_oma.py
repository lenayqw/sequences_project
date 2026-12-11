#!/usr/bin/env python
"""Step 1: download orthologs and gene sequences from OMA (https://omabrowser.org).

  python benchmark/data_curation/fetch_oma.py                                          # all 14 species pairs
  python benchmark/data_curation/fetch_oma.py --pairs ECOLI_SALTY --n-orthologs 100    # a small trial

Writes into data/:
  raw/                          everything OMA sent; reused when the script is run again
  pairs/{A}_{B}.tsv             1:1 orthologs: a query gene of species A and its ortholog in species B
  clean/{SPECIES}.cds.fa        coding DNA of the genes that passed quality control, with stop codon
  clean/{SPECIES}.pep.fa        their protein sequences
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from Bio.Seq import Seq

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "benchmark/src"))
from data.files import read_fasta, write_fasta  # noqa: E402
from evaluation.labels import SPECIES_PAIRS  # noqa: E402

API = "https://omabrowser.org/api"
RAW, PAIRS, CLEAN = REPO / "data/raw", REPO / "data/pairs", REPO / "data/clean"
PROKARYOTES = {"ECOLI", "BACSU", "SALTY", "PSEAE", "MYCTU", "METJA"}
STOP_CODONS = {"TAA", "TAG", "TGA"}
MIN_CDS_LENGTH, MAX_CDS_LENGTH = 300, 10000
N_BACKGROUND_GENES = 4000  # random genes per target species, or 2 x --n-orthologs if that is more
SEQUENCES_PER_REQUEST = 100
MAX_ATTEMPTS = 6


def request(url, method="GET", **options):
    """Send a request, waiting longer after each failed attempt."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = requests.request(method, url, timeout=120, **options)
            if response.status_code == 200:
                return response
            problem = f"HTTP {response.status_code}"
        except requests.RequestException as error:
            problem = repr(error)
        print(f"  {problem} from {url}, trying again", flush=True)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"giving up on {url} after {MAX_ATTEMPTS} attempts ({problem})")


def all_pages(url):
    """Collect a result that OMA splits over several pages."""
    rows = []
    while url:
        response = request(url)
        rows.extend(response.json())
        url = response.links.get("next", {}).get("url")
    return rows


def cached(filename, download):
    """Return the saved copy of data/raw/<filename>, or download and save it."""
    path = RAW / filename
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(download()))
    return json.loads(path.read_text())


def one_to_one_orthologs(pair):
    """1:1 orthologs of a species pair such as HUMAN_MOUSE."""
    url = f"{API}/pairs/{pair.replace('_', '/')}/?rel_type=1:1&per_page=1000"
    return cached(f"pairs_{pair}.json", lambda: all_pages(url))


def all_orthologs(pair):
    """Every ortholog relation of a species pair, also 1:n and m:n, as [query, target, type]."""
    url = f"{API}/pairs/{pair.replace('_', '/')}/?per_page=1000"
    return cached(f"allpairs_{pair}.json",
                  lambda: [(r["entry_1"]["omaid"], r["entry_2"]["omaid"], r["rel_type"])
                           for r in all_pages(url)])


def genome(species):
    """All proteins of a species with their length, gene family (hog) and main-isoform flag."""
    url = f"{API}/genome/{species}/proteins/?per_page=1000"
    return cached(f"genome_{species}.json",
                  lambda: [{"omaid": r["omaid"], "len": r["sequence_length"], "hog": r.get("oma_hog_id"),
                            "main": r.get("is_main_isoform")} for r in all_pages(url)])


def download_sequences(gene_ids):
    """Return {gene id: {"cds": coding DNA, "pep": protein}} for the genes that OMA has sequences for."""
    cache_file = RAW / "seqs.jsonl"
    records = {}
    if cache_file.exists():
        with cache_file.open() as handle:
            records = {record["omaid"]: record for record in map(json.loads, handle)}
    missing = sorted(set(gene_ids) - records.keys())
    print(f"{len(gene_ids)} sequences needed, {len(missing)} to download", flush=True)
    with cache_file.open("a") as handle:
        for start in range(0, len(missing), SEQUENCES_PER_REQUEST):
            ids = missing[start:start + SEQUENCES_PER_REQUEST]
            for entry in request(f"{API}/protein/bulk_retrieve/", method="POST", json={"ids": ids}).json():
                gene = entry.get("target")
                if gene:
                    record = {"omaid": gene["omaid"], "pep": gene.get("sequence", ""), "cds": gene.get("cdna", "")}
                    records[record["omaid"]] = record
                    handle.write(json.dumps(record) + "\n")
    return {gene: records[gene] for gene in gene_ids if gene in records}


def passes_quality_control(gene, cds, protein):
    """True if the coding DNA is complete, has only A/C/G/T and translates to the protein."""
    cds = (cds or "").upper()
    start_codons = {"ATG", "GTG", "TTG"} if gene[:5] in PROKARYOTES else {"ATG"}
    if (set(cds) - set("ACGT") or len(cds) % 3 or not MIN_CDS_LENGTH <= len(cds) <= MAX_CDS_LENGTH
            or cds[:3] not in start_codons or cds[-3:] not in STOP_CODONS):
        return False
    translated = str(Seq(cds[:-3]).translate())
    # GTG and TTG are read as Met when they start a gene, so the first residue is not compared
    return "*" not in translated and translated[1:] == protein.rstrip("*")[1:]


def save_good_genes(gene_ids):
    """Download genes and add those that pass quality control to data/clean. Returns the good genes."""
    good = {gene: record for gene, record in download_sequences(gene_ids).items()
            if passes_quality_control(gene, record["cds"], record["pep"])}
    CLEAN.mkdir(parents=True, exist_ok=True)
    for species in sorted({gene[:5] for gene in good}):
        for kind in ("cds", "pep"):
            path = CLEAN / f"{species}.{kind}.fa"
            sequences = read_fasta(path) if path.exists() else {}
            sequences.update({gene: record[kind].upper() for gene, record in good.items() if gene[:5] == species})
            write_fasta(path, sequences)
    return set(good)


def choose_genes(pair, n_orthologs, rng):
    """Draw 1:1 orthologs, and random genes of the target species that can become negatives.

    Some genes fail quality control, so more orthologs are drawn than needed.
    """
    orthologs = [(r["entry_1"]["omaid"], r["entry_2"]["omaid"]) for r in one_to_one_orthologs(pair)
                 if r["entry_1"].get("is_main_isoform") and r["entry_2"].get("is_main_isoform")]
    rng.shuffle(orthologs)
    background = [gene["omaid"] for gene in genome(pair.split("_")[1])
                  if gene["main"] and MIN_CDS_LENGTH <= 3 * gene["len"] <= MAX_CDS_LENGTH]
    n_background = min(len(background), max(N_BACKGROUND_GENES, 2 * n_orthologs))
    return orthologs[:int(1.3 * n_orthologs) + 20], rng.sample(background, n_background)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", nargs="+", default=SPECIES_PAIRS, metavar="A_B",
                        help="species pairs to download (default: all 14)")
    parser.add_argument("--n-orthologs", type=int, default=5000, help="most orthologs per species pair")
    args = parser.parse_args()
    rng = random.Random(0)

    PAIRS.mkdir(parents=True, exist_ok=True)
    for pair in args.pairs:
        orthologs, background = choose_genes(pair, args.n_orthologs, rng)
        all_orthologs(pair)  # saved now, used by the next steps
        good = save_good_genes({gene for both in orthologs for gene in both} | set(background))
        kept = [both for both in orthologs if good.issuperset(both)][:args.n_orthologs]
        pd.DataFrame(kept, columns=["query", "ortholog"]).to_csv(PAIRS / f"{pair}.tsv", sep="\t", index=False)
        print(f"{pair}: kept {len(kept)} orthologs", flush=True)


if __name__ == "__main__":
    main()
