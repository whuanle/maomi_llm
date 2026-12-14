"""Aggregate Maomi binary test results using the independent decision protocol."""
import argparse
import csv
import json
from pathlib import Path
import sys

from decision_freeze import aggregate
from freeze import ROOT, expand

sys.path.insert(0, str(ROOT / "tools/model-bench"))
from metrics import decision_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("q8", type=Path)
    parser.add_argument("q4", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    corpus = ROOT / "artifacts/community-reference/data/decision.jsonl"
    rows = [json.loads(line) for line in corpus.read_text("utf-8").splitlines()]
    expected = [f"{r['id']}-{i}" for r in rows for i in range(len(expand(r)))]
    if len(rows) != 60 or len(expected) != 156:
        raise ValueError("Unexpected decision corpus")
    records = {}
    for label, path in [("q8", args.q8), ("q4", args.q4)]:
        cases = json.loads(path.read_text("utf-8"))["results"]
        if [r["id"] for r in cases[5:]] != expected:
            raise ValueError("Incomplete or reordered reference cases")
        for case in cases:
            record = records.setdefault(case["id"], {"id": case["id"]})
            for key in ("yesProbability", "maxLogitError", "probabilityError", "maxTraceError", "minTraceCosine"):
                record[f"{label}_{key}"] = case[key]
        predictions = []
        for row in rows:
            q = row["request"]["questions"]["route"]
            kind = q["type"]
            p = [records[f"{row['id']}-{i}"][f"{label}_yesProbability"] for i in range(len(expand(row)))]
            if kind == "noul":
                value = p[0]
            elif kind == "choice":
                value = list(q["criteria"])[aggregate(kind, p)["bestIndex"]]
            else:
                value = aggregate(kind, p)["score"]
            predictions.append({kind: value})
        print(label, json.dumps(decision_scores(rows, predictions)))
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(records.values()))))
        writer.writeheader()
        writer.writerows(records.values())


if __name__ == "__main__":
    main()
