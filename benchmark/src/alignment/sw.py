"""Smith-Waterman local alignment scores for DNA and protein sequences, using parasail.

Note on gap penalties: parasail charges open + (L - 1) * extend for a gap of length L,
while BLAST charges existence + L * extension. So BLASTP's 11/1 is open=12, extend=1 here,
and the DNA setting (open=5, extend=2) is BLAST 3/2.
"""
from dataclasses import dataclass, field

import parasail

DNA_ALPHABET = "ACGT"
PROTEIN_ALPHABET = "ARNDCQEGHILKMFPSTWYV"


class InvalidSequence(ValueError):
    """Empty sequence or unexpected letters."""


@dataclass(frozen=True)
class SWConfig:
    """Alignment settings of one method."""
    method_id: str
    alphabet: str
    open: int
    extend: int
    match: int = 0
    mismatch: int = 0
    matrix_name: str = ""   # e.g. "blosum62"; empty means build a match/mismatch matrix
    _matrix: object = field(default=None, compare=False, repr=False)

    def matrix(self):
        """Substitution matrix, built on first use."""
        if self._matrix is None:
            if self.matrix_name:
                m = getattr(parasail, self.matrix_name)
            else:
                m = parasail.matrix_create(self.alphabet, self.match, self.mismatch)
            object.__setattr__(self, "_matrix", m)
        return self._matrix


def config_from_dict(method_id, d):
    """Settings from a block of alignment.yaml."""
    if d.get("matrix"):
        return SWConfig(method_id, PROTEIN_ALPHABET, int(d["gap_open"]), int(d["gap_extend"]),
                        matrix_name=d["matrix"])
    return SWConfig(method_id, DNA_ALPHABET, int(d["gap_open"]), int(d["gap_extend"]),
                    match=int(d["match"]), mismatch=int(d["mismatch"]))


def validate(seq, cfg):
    """Raise InvalidSequence if seq cannot be aligned."""
    if not seq:
        raise InvalidSequence("empty sequence")
    bad = set(seq) - set(cfg.alphabet)
    if bad:
        raise InvalidSequence(f"invalid characters for {cfg.method_id}: {''.join(sorted(bad))}")


def make_profile(query, cfg):
    """Query profile, reused for all candidates."""
    validate(query, cfg)
    return parasail.profile_create_sat(query, cfg.matrix())


def sw_profile_score(profile, b, cfg):
    """Score of sequence b against a query profile."""
    validate(b, cfg)
    return parasail.sw_striped_profile_sat(profile, b, cfg.open, cfg.extend).score
