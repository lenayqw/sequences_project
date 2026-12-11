"""MinHash sketches with sourmash."""
from sourmash import MinHash

from sketch.kmers import check_sequence


def build_sketch(sequence, representation, k, n, seed):
    """Bottom-n MinHash sketch; for protein, k counts amino acids."""
    check_sequence(sequence, representation)
    sketch = MinHash(n=n, ksize=k, seed=seed, is_protein=representation == "protein")
    if len(sequence) >= k:
        if representation == "dna":
            sketch.add_sequence(sequence)
        else:
            sketch.add_protein(sequence)
    return sketch


def sketch_jaccard(first, second):
    """Jaccard similarity estimated from two sketches."""
    # sourmash keeps the n smallest hashes of the union and counts how many are in both sketches.
    if len(first) == 0 or len(second) == 0:
        return 0.0
    return first.jaccard(second)
