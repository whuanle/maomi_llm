"""Summarize actual C# numeric outputs and fixed decision-task quality."""
import hashlib
import json
import sys
from pathlib import Path

from decision_freeze import aggregate
from freeze import ROOT

sys.path.insert(0, str(ROOT / "tools/model-bench"))
from metrics import decision_scores


def main():
    base = ROOT / "artifacts/jevos-reference"
    actual = json.loads((base / "csharp-full.json").read_text("utf-8"))
    reference = json.loads((base / "reference-full.json").read_text("utf-8"))
    reference_decisions = json.loads((base / "decision-reference.json").read_text("utf-8"))
    lookup = {r["id"]: r for r in actual["results"]}
    if len(lookup) != 161 or len(lookup) != len(reference["cases"]):
        raise ValueError("Incomplete numeric run")
    rows = [json.loads(line) for line in (ROOT / "artifacts/community-reference/data/decision.jsonl").read_text("utf-8").splitlines()]
    expected = {r["id"]: r for r in reference_decisions["decisions"]}
    predictions = []
    max_distribution = max_score = max_confidence = 0.
    for row in rows:
        q = row["request"]["questions"]["route"]
        kind = q["type"]
        n = 1 if kind == "noul" else len(q["criteria"]) if kind == "choice" else len(q["criteria"]) - 1
        ps = [lookup[row["id"] + f"-{i}"]["yesProbability"] for i in range(n)]
        prediction = {"id": row["id"], "success": True, "binaryProbabilities": ps}
        if kind == "noul":
            prediction["noul"] = ps[0]
        else:
            result = aggregate(kind, ps)
            gold = expected[row["id"]]
            max_distribution = max(max_distribution, max(abs(a - b) for a, b in zip(result["probabilities"], gold["probabilities"])))
            max_confidence = max(max_confidence, abs(result["confidence"] - gold["confidence"]))
            if kind == "choice":
                if result["bestIndex"] != gold["bestIndex"]:
                    raise ValueError("Choice reference changed")
                prediction["choice"] = list(q["criteria"])[result["bestIndex"]]
            else:
                max_score = max(max_score, abs(result["score"] - gold["score"]))
                prediction["score"] = result["score"]
            prediction.update(result)
        predictions.append(prediction)
    numeric = actual["results"]
    traces = [r for r in numeric if r["maxTraceError"] or r["minTraceCosine"] < 1]
    summary = {"modelSha256": reference["modelSha256"], "numericCases": len(numeric), "numericChecks": actual["checks"],
               "maxLogitError": max(r["maxLogitError"] for r in numeric), "maxProbabilityError": max(r["probabilityError"] for r in numeric),
               "maxTraceError": max(r["maxTraceError"] for r in numeric), "minTraceCosine": min(r["minTraceCosine"] for r in numeric),
               "decisionSamples": len(rows), "maxAggregatedDistributionError": max_distribution, "maxScoreError": max_score,
               "maxConfidenceError": max_confidence, "quality": decision_scores(rows, predictions), "predictions": predictions,
               "note": "Quality scores on original fixed 60 cases. Final distributions derived independently from actual C# binary outputs; separate public Choose/Score suite verifies production aggregation. No case deletion or input-specific model fixes.",
               "numericBuild": {name: hashlib.sha256((ROOT / "artifacts/jevos-build/bin/Maomi.LLM.JevOS.Tests/release" / name).read_bytes()).hexdigest()
                                for name in ("Maomi.LLM.Runtime.dll", "Maomi.LLM.Runtime.Jev.JevOS.dll", "Maomi.LLM.JevOS.Tests.dll")},
               "referenceSha256": hashlib.sha256((base / "reference-full.json").read_bytes()).hexdigest(),
               "resources": {k: v for k, v in actual.items() if k not in ("checks", "results")}}
    if max_distribution > .002 or max_score > .002 or max_confidence > .002 or any(summary["resources"].values()):
        raise ValueError("Decision/resource gate failed")
    (base / "qualification-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("predictions",)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
