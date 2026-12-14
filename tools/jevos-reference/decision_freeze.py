"""Freeze final decision distributions from independent binary reference logits."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from freeze import ROOT, MODEL_SHA, Q4_SHA, TOKENIZER_SHA, Reference, prompt


def aggregate(kind, probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    if kind == "choice":
        p = p / p.sum() if p.sum() else np.full(p.size, 1 / p.size)
        best = int(np.argmax(p))
        return {"probabilities": p.tolist(), "bestIndex": best, "confidence": float(np.clip((p[best] - 1 / p.size) / (1 - 1 / p.size), 0, 1))}
    # Upstream pool-adjacent-violators: equivalent Euclidean projection onto the
    # nonincreasing cone, then adjacent cumulative differences.
    pools = []
    for x in p:
        pools.append([float(x), 1])
        while len(pools) > 1 and pools[-2][0] / pools[-2][1] < pools[-1][0] / pools[-1][1]:
            v, n = pools.pop()
            pools[-1][0] += v
            pools[-1][1] += n
    ge = np.concatenate([np.repeat(v / n, n) for v, n in pools])
    p = np.maximum(0, -np.diff(np.r_[1., ge, 0.]))
    best = int(np.argmax(p))
    positions = np.arange(p.size)
    denominator = np.mean(np.abs(positions - (p.size - 1) / 2))
    return {"probabilities": p.tolist(), "score": float(p @ positions), "confidence": float(np.clip(1 - p @ np.abs(positions - best) / denominator, 0, 1)),
            "pavMerged": bool(any(probabilities[i] < probabilities[i + 1] for i in range(len(probabilities) - 1)))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--q4", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    base = ROOT / "artifacts/jevos-reference"
    expected = Q4_SHA if args.q4 else MODEL_SHA
    source_path = args.reference or base / ("reference-q4.json" if args.q4 else "reference-full.json")
    destination = args.output or base / ("decision-q4.json" if args.q4 else "decision-reference.json")
    reference = json.loads(source_path.read_text("utf-8"))
    if reference["modelSha256"] != expected:
        raise ValueError("Model reference mismatch")
    corpus = ROOT / "artifacts/community-reference/data/decision.jsonl"
    ps = {r["id"]: r["yesProbability"] for r in reference["cases"]}
    rows = [json.loads(line) for line in corpus.read_text("utf-8").splitlines()]
    decisions = []
    for row in rows:
        q = row["request"]["questions"]["route"]
        if q["type"] == "noul":
            continue
        values = [k + ": " + v for k, v in q["criteria"].items()] if q["type"] == "choice" else q["criteria"]
        n = len(values) if q["type"] == "choice" else len(values) - 1
        probabilities = [ps[row["id"] + f"-{i}"] for i in range(n)]
        decisions.append({"id": row["id"], "kind": q["type"], "evidence": row["request"]["state"], "instructions": q["instructions"], "values": values,
                          "binaryProbabilities": probabilities, **aggregate(q["type"], probabilities)})
    probes = [next(r for r in decisions if r["id"] == key) for key in ("routing-billing-0", "routing-zh-billing-0", "emotion-2-0")]
    tokenizer_path = Path("G:/models/maomi-bench/jevos-v4/model/tokenizer.json")
    model_path = Path("G:/models/maomi-bench/jevos-v4") / ("jevos-v4-q4_k_m.gguf" if args.q4 else "jevos-v4-q8_0.gguf")
    if hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Frozen tokenizer hash mismatch")
    with model_path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError("Frozen GGUF hash mismatch")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    model = Reference(model_path, 4)
    for case in [dict(id="reordered-scale", kind="score", evidence="I am angry about the repeated failures.", instructions="How angry is the customer?", values=["calm", "furious", "annoyed", "angry"]),
                 dict(id="first-max-tie", kind="choice", evidence="Text.", instructions="Which candidate fits?", values=["same", "same "])]:
        v = case["values"]
        if case["kind"] == "choice":
            body = case["instructions"] + "\nCandidates:" + "".join("\n- " + x for x in v)
            questions = [body + "\nAmong the candidates, is it this one?\nCandidate: " + x for x in v]
        else:
            body = case["instructions"] + "\nScale from lowest to highest: " + " < ".join(v)
            questions = [body + "\nIs the answer at the following level or higher?\nLevel: " + x for x in v[1:]]
        probabilities = [model.infer(tokenizer.encode(prompt(case["evidence"], q), add_special_tokens=False).ids)["yesProbability"] for q in questions]
        probes.append({**case, "binaryProbabilities": probabilities, **aggregate(case["kind"], probabilities)})
    print([(r["id"], r["binaryProbabilities"], r.get("pavMerged"), r.get("confidence")) for r in probes[-2:]], flush=True)
    if probes[-1]["bestIndex"] != 0 or probes[-1]["confidence"] != 0:
        raise ValueError("Required PAV/tie probes did not exercise intended reference branches")
    output = {"modelSha256": expected, "binaryReferenceSha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
              "corpusSha256": hashlib.sha256(corpus.read_bytes()).hexdigest(), "reference": "feder-cr/jev pinned choice.hpp/score.hpp; independent Torch binary probabilities + NumPy aggregation", "decisions": decisions, "probes": probes,
              "mathCases": [{"kind": kind, "binaryProbabilities": p, **aggregate(kind, p)} for kind, p in [("score", [.1, .9, .2]), ("score", [.1, .2, .9]), ("score", [1., 0., 1.]), ("choice", [0., 0., 0.]), ("choice", [.5, .5, .2])]]}
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=1), "utf-8")
    print("Frozen", len(decisions), "distributions and", len(probes), "public-session probes")
    print([(r["id"], r["binaryProbabilities"], r.get("pavMerged")) for r in probes[-2:]])


if __name__ == "__main__":
    main()
