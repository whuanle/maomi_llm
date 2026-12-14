"""Task metrics with no model/backend dependencies."""
import math


def edit_distance(a, b):
    if len(a) > len(b):
        a, b = b, a
    row = list(range(len(a) + 1))
    for i, right in enumerate(b, 1):
        previous, row[0] = row[0], i
        for j, left in enumerate(a, 1):
            old = row[j]
            row[j] = min(row[j] + 1, row[j - 1] + 1, previous + (left != right))
            previous = old
    return row[-1]


def ocr_scores(pairs):
    if not pairs:
        return {"samples": 0, "cer": None, "nonWhitespaceCer": None, "exactMatch": None}
    clean = lambda text: "".join(c for c in text if not c.isspace())
    count = sum(len(truth) for truth, _ in pairs)
    no_space = sum(len(clean(truth)) for truth, _ in pairs)
    return {"samples": len(pairs), "cer": sum(edit_distance(t, p) for t, p in pairs) / count if count else None,
            "nonWhitespaceCer": sum(edit_distance(clean(t), clean(p)) for t, p in pairs) / no_space if no_space else None,
            "exactMatch": sum(t == p for t, p in pairs) / len(pairs)}


def classification_scores(truth, prediction, labels):
    if len(truth) != len(prediction):
        raise ValueError("Prediction count differs from truth")
    if not truth:
        return {"samples": 0, "accuracy": None, "macroF1": None}
    scores = []
    for label in labels:
        tp = sum(t == p == label for t, p in zip(truth, prediction))
        fp = sum(t != label and p == label for t, p in zip(truth, prediction))
        fn = sum(t == label and p != label for t, p in zip(truth, prediction))
        scores.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)
    return {"samples": len(truth), "accuracy": sum(t == p for t, p in zip(truth, prediction)) / len(truth),
            "macroF1": sum(scores) / len(scores)}


def percentiles(values):
    if not values:
        return {"p50Ms": None, "p95Ms": None, "p99Ms": None}
    ordered = sorted(values)
    return {f"p{p}Ms": ordered[max(0, math.ceil(len(ordered) * p / 100) - 1)] for p in (50, 95, 99)}


def decision_scores(rows, predictions):
    result = {}
    for language in ("all", "en", "zh"):
        pairs = [(r, p) for r, p in zip(rows, predictions) if r.get("kind", "choice") == "choice" and (language == "all" or r["language"] == language)]
        result[f"choice-{language}"] = classification_scores([r["truth"] for r, _ in pairs], [p.get("choice") for _, p in pairs], ["billing", "shipping", "technical"])
    pairs = [(r, p) for r, p in zip(rows, predictions) if r.get("kind") == "noul"]
    valid = [(r, p["noul"]) for r, p in pairs if isinstance(p.get("noul"), (float, int)) and math.isfinite(p["noul"]) and 0 <= p["noul"] <= 1]
    result["noul"] = {"samples": len(pairs), "valid": len(valid), "accuracy": sum((value >= .5) == r["truth"] for r, value in valid) / len(pairs) if pairs else None,
                      "brierOnValid": sum((value - r["truth"]) ** 2 for r, value in valid) / len(valid) if valid else None}
    pairs = [(r, p) for r, p in zip(rows, predictions) if r.get("kind") == "score"]
    valid = [(r, p["score"]) for r, p in pairs if isinstance(p.get("score"), (float, int)) and math.isfinite(p["score"]) and 0 <= p["score"] <= 3]
    result["score"] = {"samples": len(pairs), "valid": len(valid), "maeOnValid": sum(abs(value - r["truth"]) for r, value in valid) / len(valid) if valid else None,
                       "nearestLevelAccuracy": sum(int(math.floor(value + .5)) == r["truth"] for r, value in valid) / len(pairs) if pairs else None}
    return result
