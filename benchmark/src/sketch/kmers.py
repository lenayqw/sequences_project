"""K-mer sets and exact Jaccard similarity."""
ALPHABET = {"dna": set("ACGT"), "protein": set("ACDEFGHIKLMNPQRSTVWY")}
COMPLEMENT = str.maketrans("ACGT", "TGCA")


def check_sequence(sequence, representation):
    """Raise an error for unexpected letters."""
    unexpected = set(sequence) - ALPHABET[representation]
    if unexpected:
        raise ValueError(f"{representation} sequence has unexpected letters: {''.join(sorted(unexpected))}")


def kmer_set(sequence, representation, k):
    """All k-mers; DNA k-mers are canonical, as in sourmash."""
    check_sequence(sequence, representation)
    kmers = [sequence[i:i + k] for i in range(len(sequence) - k + 1)]
    if representation == "protein":
        return set(kmers)
    reverse = sequence.translate(COMPLEMENT)[::-1]
    n = len(sequence)
    return {min(kmer, reverse[n - i - k:n - i]) for i, kmer in enumerate(kmers)}


def exact_jaccard(first, second):
    """Jaccard similarity of two k-mer sets."""
    # An empty set means "no information", so it scores 0, not 1.
    if not first or not second:
        return 0.0
    shared = len(first & second)
    return shared / (len(first) + len(second) - shared)
