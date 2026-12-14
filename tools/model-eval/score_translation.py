"""Score one actual C# ben corpus report against the frozen Marian references."""
import argparse
import hashlib
import json
import math
from pathlib import Path

SHAS = {"f32": "a699f3469067079dc1fe20f6431bd7853ef3a2feb9ecf9bcab5179f8a1be5e63", "f16": "a341c486ce21b26f81f62b5ec3223d00132ad08342e3119c6e6befb8ad335fbd", "q8_0": "5abeccb151d6778d8cb632367d038fc7b8d345af469a573833185afaf637a2b2"}
REFERENCES = {"evaluation-corpus.jsonl": "d9bbf4fefea253612c5d79a573ea5db5f3b9ead04b48e5340e4d1489cf3822e2", "reference-F32.json": "065c83a558fdc1a86d3a54704139212e72e18c6b62267beaafdb1d5dd67f5039", "reference-F16.json": "ecc4eea8b6171d5943e8091c4b94cb9e66a67186c0af2df87d140b35606141d2", "reference-Q8_0.json": "cfdd931ad244e9578448fa355b6562f520ef0675aaf412b66e7b445703782024"}


def score(references, predictions, output):
    if output.resolve().is_relative_to(references.resolve()) or output.resolve() == predictions.resolve():
        raise ValueError("Scoring output must not overwrite references or predictions")
    raw = predictions.read_bytes()
    report = json.loads(raw)
    precision = next((p for p, sha in SHAS.items() if sha == report.get("modelSha256")), None)
    if precision is None:
        raise ValueError("Unknown model SHA256")
    for filename, expected in REFERENCES.items():
        if hashlib.sha256((references / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen reference hash mismatch: {filename}")
    corpus_raw = (references / "evaluation-corpus.jsonl").read_bytes()
    corpus_sha = hashlib.sha256(corpus_raw).hexdigest()
    if report.get("corpusSha256") != corpus_sha:
        raise ValueError("Corpus SHA256 mismatch")
    rows = [json.loads(line) for line in corpus_raw.decode("utf-8").splitlines()]
    actual = report.get("corpus", [])
    if len(rows) != 56 or len(actual) != 56 or len({p["id"] for p in actual}) != 56:
        raise ValueError("Expected 56 unique complete predictions")
    baseline = json.loads((references / "reference-F32.json").read_text(encoding="utf-8"))
    same = json.loads((references / f"reference-{precision.upper()}.json").read_text(encoding="utf-8"))
    for row, pred, oracle in zip(rows, actual, same["translations"]):
        ids = pred["tokenIds"]
        if pred["id"] != row["id"] or pred["input"] != row["source"] or pred["inputSha256"] != hashlib.sha256(row["source"].encode()).hexdigest():
            raise ValueError("Prediction/source identity mismatch")
        if not 2 <= len(ids) <= 161 or ids[0] != 65000 or ids[-1] != 0 or any(type(n) is not int or n < 1 or n >= 65000 for n in ids[1:-1]):
            raise ValueError("Invalid complete greedy token IDs")
        if pred["generatedTokens"] != len(ids) - 1 or not 2 <= pred["sourceTokens"] <= 512 or pred["reachedTokenLimit"]:
            raise ValueError("Truncated/inconsistent prediction")
        if not math.isfinite(pred["milliseconds"]) or pred["milliseconds"] < 0:
            raise ValueError("Invalid inference timing")
        if ids == oracle["output_ids"] and pred["text"] != oracle["output"]:
            raise ValueError("Token/text mismatch against independently decoded sequence")
    import sacrebleu
    if sacrebleu.__version__ != "2.5.1":
        raise ValueError("Expected SacreBLEU 2.5.1")
    bleu, chrf = sacrebleu.metrics.BLEU(tokenize="zh"), sacrebleu.metrics.CHRF(word_order=0)
    hyp, refs = [p["text"] for p in actual[:48]], [row["reference"] for row in rows[:48]]
    b, c = bleu.corpus_score(hyp, [refs]).score, chrf.corpus_score(hyp, [refs]).score
    f32_match = sum(pred["tokenIds"] == ref["output_ids"] for pred, ref in zip(actual, baseline["translations"]))
    same_match = sum(pred["tokenIds"] == ref["output_ids"] for pred, ref in zip(actual, same["translations"]))
    old_boundary = {row["id"]: row["checks"] for row in baseline["boundaries"]}
    boundaries = [{"id": row["id"], "checks": {term: term in pred["text"] for term in row["checks"]}, "text": pred["text"]} for row, pred in zip(rows, actual) if row["checks"]]
    no_new = all(not passed or row["checks"][term] for row in boundaries for term, passed in old_boundary[row["id"]].items())
    delta, agreement = {"f32": (0, 1), "f16": (1, .9), "q8_0": (2, .7)}[precision]
    passed = same_match == 56 and f32_match / 56 >= agreement and baseline["bleu"] - b <= delta and baseline["chrF"] - c <= delta and no_new
    result = {"precision": precision, "modelSha256": report["modelSha256"], "corpusSha256": corpus_sha, "predictionsSha256": hashlib.sha256(raw).hexdigest(),
              "actualMode": report["actualMode"], "fma": report["fma"], "arithmetic": "F32 activations and existing native/packed kernel reduction policy", "samples": 56,
              "samePrecisionExactSequences": same_match, "f32ExactSequences": f32_match, "bleu48": b, "chrF48": c,
              "bleuSignature": str(bleu.get_signature()), "chrFSignature": str(chrf.get_signature()), "boundaries": boundaries, "passed": passed}
    output.parent.mkdir(parents=True, exist_ok=True)
    transcript = output.with_suffix(".predictions.jsonl")
    lines = [json.dumps({"id": pred["id"], "source": pred["input"], "text": pred["text"], "generatedTokenIds": pred["tokenIds"][1:], "forcedEos": pred["reachedTokenLimit"],
                         "modelSha256": report["modelSha256"], "corpusSha256": corpus_sha, "precision": precision, "actualMode": report["actualMode"], "fma": report["fma"]}, ensure_ascii=False, separators=(",", ":")) for pred in actual]
    transcript.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result["predictionJsonl"] = str(transcript.resolve())
    result["predictionJsonlSha256"] = hashlib.sha256(transcript.read_bytes()).hexdigest()
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if not passed:
        raise ValueError(f"Translation quality gate failed: {output}")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(score(a.references, a.predictions, a.output), ensure_ascii=True))


if __name__ == "__main__":
    main()
