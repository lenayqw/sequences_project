"""The gate: trust a confident sketch, otherwise align."""
import math


def top_and_margin(scores, candidate_ids):
    """Best score, its lead over the second, and the best candidate."""
    # Ties go to the lower candidate id, the same rule as the evaluator. A missing (NaN) score ranks last.
    if len(scores) == 0:
        return None, None, None
    order = sorted(range(len(scores)), key=lambda i: (-scores[i] if scores[i] == scores[i] else math.inf,
                                                      candidate_ids[i]))
    top = scores[order[0]]
    margin = top - scores[order[1]] if len(scores) > 1 else top
    return top, margin, candidate_ids[order[0]]


def is_informative(top):
    """False if the sketches share nothing."""
    # An all-zero sketch says nothing, so it can never be "confident".
    return top is not None and math.isfinite(top) and top > 0


def accepts(stage, top, margin):
    """True if the sketch is confident enough to skip alignment."""
    if stage.get("min_top") is None or stage.get("min_margin") is None:
        return False
    return is_informative(top) and top >= stage["min_top"] and margin >= stage["min_margin"]


def run_policy(policy, candidate_ids, compute_scores):
    """Apply a policy to one task, scoring only the methods it needs."""
    features = {"dna_top_score": None, "dna_margin": None, "protein_top_score": None, "protein_margin": None}
    computed, methods_run = {}, []

    def get(method_id):
        if method_id not in computed:
            computed[method_id] = compute_scores(method_id)
            methods_run.append(method_id)
        return computed[method_id]

    for number, stage in enumerate(policy.get("stages", []), 1):
        scores = get(stage["method"])
        top, margin, _ = top_and_margin(scores, candidate_ids)
        prefix = "dna" if stage["method"].startswith("dna") else "protein"
        features[prefix + "_top_score"], features[prefix + "_margin"] = top, margin
        if accepts(stage, top, margin):
            return {"selected_method": stage["method"], "scores": scores, "rule_id": f"stage{number}_accept",
                    "features": features, "methods_run": methods_run}

    fallback = policy["fallback"]
    if fallback["type"] == "fixed":
        selected, rule_id = fallback["method"], "fallback_fixed"
    else:  # dna_top_switch: DNA SW if the DNA sketch top score is high, else protein SW
        dna_top = features["dna_top_score"]
        high = is_informative(dna_top) and dna_top >= fallback["threshold"]
        selected = fallback["high"] if high else fallback["low"]
        rule_id = "fallback_dna_top_high" if high else "fallback_dna_top_low"
    return {"selected_method": selected, "scores": get(selected), "rule_id": rule_id,
            "features": features, "methods_run": methods_run}
