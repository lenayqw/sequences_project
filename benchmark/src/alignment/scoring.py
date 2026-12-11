"""SW scoring for the adaptive method. Gives the same scores as run_alignment.py."""
from pathlib import Path

import yaml

from . import sw

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "alignment.yaml"
_configs = {}


def get_config(method_id, params):
    """Settings of a method, loaded once."""
    key = (method_id, tuple(sorted((params or {}).items())))
    if key not in _configs:
        # no params given -> use the settings in configs/alignment.yaml
        block = params or yaml.safe_load(open(CONFIG_PATH))["methods"][method_id]
        _configs[key] = sw.config_from_dict(method_id, block)
    return _configs[key]


def score_task(method_id, query_sequence, candidate_sequences, params=None):
    """Scores of all candidates of one query."""
    if method_id not in ("dna_sw", "protein_sw"):
        raise ValueError(f"unknown alignment method: {method_id}")
    cfg = get_config(method_id, params)
    profile = sw.make_profile(query_sequence, cfg)
    scores = [float(sw.sw_profile_score(profile, c, cfg)) for c in candidate_sequences]
    return {"scores": scores}
