'''
def normalize_and_average_scores(score_dict):
    normalized = {}
    for key, val in score_dict.items():
        if key.endswith("_score"):
            normalized[key] = 1 / (1 + val)  # Example normalization
        else:
            normalized[key] = val
    avg_score = sum(normalized[k] for k in normalized if k.endswith("_score")) / len(
        [k for k in normalized if k.endswith("_score")]
    )
    normalized["average_score"] = avg_score
    return normalized
'''

# Extension: Normalize evaluation scores in HealthcareProblem
def normalize_and_average_scores(score_dict):
    keys = ["er_treatment_score", "sent_home_score", "processed_score"]
    values = [score_dict[k] for k in keys]
    min_vals = [0.0, 0.0, 0.0]
    max_vals = [100.0, 100.0, 10000.0]  # Set based on empirical bounds or documentation
    normalized = [(v - minv) / (maxv - minv + 1e-6) for v, minv, maxv in zip(values, min_vals, max_vals)]
    final_score = sum(normalized) / len(normalized)
    score_dict["final_score"] = final_score
    return score_dict