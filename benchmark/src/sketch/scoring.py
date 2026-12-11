"""Score the candidates of a query with Jaccard or MinHash."""
import time

from sketch.batched import BatchedIndex
from sketch.kmers import exact_jaccard, kmer_set
from sketch.minhash import build_sketch, sketch_jaccard

# method id -> (sequence type, exact k-mer set or MinHash sketch)
METHODS = {
    "dna_jaccard": ("dna", "exact"),
    "protein_jaccard": ("protein", "exact"),
    "dna_minhash": ("dna", "minhash"),
    "protein_minhash": ("protein", "minhash"),
}


def build_feature(sequence, method_id, params):
    """K-mer set or sketch of a sequence."""
    representation, kind = METHODS[method_id]
    if kind == "exact":
        return kmer_set(sequence, representation, params["k"])
    return build_sketch(sequence, representation, params["k"], params["n"], params["seed"])


def compare(first, second, method_id):
    """Similarity of two k-mer sets or sketches."""
    if METHODS[method_id][1] == "exact":
        return exact_jaccard(first, second)
    return sketch_jaccard(first, second)


def score_task(method_id, query, candidates, params):
    """Cold mode: everything is built inside the task."""
    start = time.perf_counter()
    query_feature = build_feature(query, method_id, params)
    features = [build_feature(sequence, method_id, params) for sequence in candidates]
    built = time.perf_counter()
    scores = [compare(query_feature, feature, method_id) for feature in features]
    done = time.perf_counter()
    return {"scores": scores, "preprocess_ms": 1000 * (built - start), "score_ms": 1000 * (done - built)}


def score_with_index(method_id, query, candidate_ids, index, params):
    """Warm mode: candidate features were built ahead of time."""
    start = time.perf_counter()
    feature = build_feature(query, method_id, params)
    built = time.perf_counter()
    if isinstance(index, BatchedIndex):
        scores = index.scores(feature, candidate_ids)
    else:
        scores = [compare(feature, index[c], method_id) for c in candidate_ids]
    done = time.perf_counter()
    return {"scores": scores, "preprocess_ms": 1000 * (built - start), "score_ms": 1000 * (done - built)}
