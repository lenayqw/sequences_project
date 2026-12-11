"""Compare one sketch with many at once."""
import numpy as np


class BatchedIndex:
    """Same scores as sourmash, all candidates compared in one numpy pass."""

    def __init__(self, sketches, n):
        self.n = n
        hashes = {gene: np.sort(np.fromiter(s.hashes, dtype=np.uint64)) for gene, s in sketches.items()}
        self.vocab = np.unique(np.concatenate(list(hashes.values())))
        self.ids = {gene: np.searchsorted(self.vocab, h).astype(np.int32) for gene, h in hashes.items()}
        self.rank = np.zeros(len(self.vocab) + 1, dtype=np.int32)

    def scores(self, query_sketch, candidate_ids):
        """MinHash similarity of the query to each candidate."""
        count = len(candidate_ids)
        query = np.sort(np.fromiter(query_sketch.hashes, dtype=np.uint64))
        if len(query) == 0:
            return [0.0] * count
        candidates = [self.ids[gene] for gene in candidate_ids]
        sizes = np.array([len(c) for c in candidates], dtype=np.int64)

        # rank of each query hash (1-based), looked up for every candidate hash; 0 = not in the query
        position = np.searchsorted(self.vocab, query)
        known = (position < len(self.vocab)) & (self.vocab[np.minimum(position, len(self.vocab) - 1)] == query)
        self.rank[position[known]] = np.arange(1, len(query) + 1, dtype=np.int32)[known]
        rank_in_query = self.rank[np.concatenate(candidates)]
        self.rank[position[known]] = 0

        # a shared hash is kept when |union up to it| = rank in query + rank in candidate - shared so far <= n
        hit = np.flatnonzero(rank_in_query)
        ends = np.cumsum(sizes)
        owner = np.searchsorted(ends, hit, side="right")
        candidate_rank = hit - (ends - sizes)[owner] + 1
        shared_total = np.bincount(owner, minlength=count)
        shared_so_far = np.arange(len(hit)) - (np.cumsum(shared_total) - shared_total)[owner] + 1
        union_so_far = rank_in_query[hit].astype(np.int64) + candidate_rank - shared_so_far
        kept_shared = np.bincount(owner[union_so_far <= self.n], minlength=count)
        kept = np.minimum(self.n, len(query) + sizes - shared_total)
        scores = np.zeros(count)
        nonempty = sizes > 0
        scores[nonempty] = kept_shared[nonempty] / kept[nonempty]
        return scores.tolist()
