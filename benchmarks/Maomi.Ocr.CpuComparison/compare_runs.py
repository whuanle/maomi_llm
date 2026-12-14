"""Compare independently timed CPU runs with the same inputs and arithmetic."""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def compare(previous, current, version):
    if (previous / "data/rows.tsv").read_bytes() != (
        current / "data/rows.tsv"
    ).read_bytes():
        raise ValueError("Corpus differs")
    old, new = (read(d / version / "full-maomi.json") for d in (previous, current))
    for key in ("version", "engine", "fp32", "count", "lanes", "repeat", "affinity"):
        if old[key] != new[key]:
            raise ValueError(f"Different {key}")
    if old["engine"] != "maomi" or new["version"] != version:
        raise ValueError("Unexpected engine or model")
    pairs = list(zip(old["outputs"], new["outputs"], strict=True))
    if len(pairs) != 176 or any(a["Id"] != b["Id"] for a, b in pairs):
        raise ValueError("Expected the same 176 rows")
    changed = [a["Id"] for a, b in pairs if a["Text"] != b["Text"]]
    deltas = [abs(a["Score"] - b["Score"]) for a, b in pairs]
    print(
        version,
        "fp32",
        new["fp32"],
        "changed text",
        changed,
        "changed scores",
        sum(d != 0 for d in deltas),
        "max delta",
        max(deltas),
        "resident delta",
        new["resident"] - old["resident"],
    )
    if changed:
        raise ValueError("Recognition drift")
    for group, metric in (("single", "p50"), ("full", "p50"), ("dedicated", "rate")):
        before, after = (
            read(d / version / "summary.json")["maomi"][group][metric]
            for d in (previous, current)
        )
        print(
            group,
            metric,
            before,
            after,
            "speedup",
            before / after if metric == "p50" else after / before,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    for model in ("v5", "v6"):
        compare(args.previous, args.current, model)
