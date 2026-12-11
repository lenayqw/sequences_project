"""Names and order of the benchmarks, methods and species pairs in the tables and figures."""

BENCHMARKS = {  # folder in data/: name in the tables
    "random_6": "Random, 6 candidates",
    "random_20": "Random, 20 candidates",
    "random_100": "Random, 100 candidates",
    "random_1000": "Random, 1,000 candidates",
    "paralog_6": "Paralog-rich, 6 candidates",
    "paralog_1000": "Paralog-rich, 1,000 candidates",
}

METHOD_LABELS = {
    "protein_sw": "Protein SW",
    "dna_sw": "DNA SW",
    "3di_sw": "3Di SW",
    "protein_jaccard": "Protein Jaccard (exact)",
    "protein_minhash": "Protein MinHash",
    "dna_jaccard": "DNA Jaccard (exact)",
    "dna_minhash": "DNA MinHash",
    "3di_jaccard": "3Di Jaccard (exact)",
    "3di_minhash": "3Di MinHash",
    "adaptive": "Adaptive method",
}

# ordered from closely to distantly related
HUMAN_PAIRS = ["HUMAN_MOUSE", "HUMAN_CHICK", "HUMAN_DANRE", "HUMAN_DROME", "HUMAN_CAEEL", "HUMAN_DICDI",
               "HUMAN_YEAST", "HUMAN_ARATH", "HUMAN_ECOLI"]
ECOLI_PAIRS = ["ECOLI_SALTY", "ECOLI_PSEAE", "ECOLI_BACSU", "ECOLI_MYCTU", "ECOLI_METJA"]
SPECIES_PAIRS = HUMAN_PAIRS + ECOLI_PAIRS

SPECIES_NAMES = {
    "HUMAN": "human", "MOUSE": "mouse", "CHICK": "chicken", "DANRE": "zebrafish", "DROME": "fruit fly",
    "CAEEL": "C. elegans", "DICDI": "Dictyostelium", "YEAST": "yeast", "ARATH": "Arabidopsis",
    "ECOLI": "E. coli", "SALTY": "Salmonella", "PSEAE": "Pseudomonas", "BACSU": "B. subtilis",
    "MYCTU": "M. tuberculosis", "METJA": "M. jannaschii",
}
