"""Alternate eight language directions in one session and compare every result with the baseline."""
import argparse
import json
from pathlib import Path
import tempfile

import psutil

from single_core import HERE, LAB, run, write

CORES = {"plamo": 18, "hunyuan": 19, "index": 17}
PAIRS = ("en-ja", "ja-en", "zh-fr", "fr-zh", "en-fr", "fr-en", "zh-ja", "ja-zh")
REFERENCE = HERE / "reference"


def cases():
    groups = {}
    for pair in PAIRS:
        path = REFERENCE / f"data/dev.{pair}.jsonl"
        for row in map(json.loads, path.read_bytes().splitlines()):
            groups.setdefault((row["group"], pair), row)
    return [groups[f"q{i}", pair] for i in range(1, 6) for pair in PAIRS]


def measure(model, scratch):
    selected = cases()
    identifiers = [row["id"] for row in selected]
    manifest = scratch / "mixed.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected), encoding="utf8")
    warmup = scratch / "warmup.jsonl"
    warmup.write_bytes((REFERENCE / "data/warmup.en-ja.jsonl").read_bytes().splitlines()[0] + b"\n")
    reports = [run(model, version, manifest, warmup, identifiers, core=CORES[model], folder="multilingual")
               for version in ("candidate", "base")]
    expected = REFERENCE / f"lengths/{model}.jsonl"
    lengths = {r["id"]: r for r in map(json.loads, expected.read_bytes().splitlines())}
    assert reports[0]["summary"]["first"] == reports[1]["summary"]["first"]
    for sample, current, original in zip(selected, reports[0]["results"], reports[1]["results"], strict=True):
        identifier = sample["id"]
        output = current["output"] or {}
        tokens = lengths[identifier]
        match = original["status"] == current["status"] and original["output"] == current["output"]
        yield dict(id=identifier, group=sample["group"], status=current["status"], matchesBaseline=match,
                   promptMatches=output.get("inputTokens") == tokens["input"],
                   rawMatches=output.get("sourceTokens") == tokens["raw"], generated=output.get("generated"),
                   text=output.get("text"), reference=sample["reference"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=CORES)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([CORES[args.model]])
    with tempfile.TemporaryDirectory(dir=LAB) as directory:
        rows = list(measure(args.model, Path(directory)))
        write(f"decoder/results/multilingual/{args.model}.csv", rows)
        print(args.model, {key: sum(bool(row[key]) for row in rows)
                           for key in ("matchesBaseline", "promptMatches", "rawMatches")})
