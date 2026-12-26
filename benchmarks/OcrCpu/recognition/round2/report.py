"""Verify saved output equality and export one summary per process."""
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def edits(source, target):
    prev = list(range(len(target) + 1))
    for i, x in enumerate(source, 1):
        curr = [i]
        for j, y in enumerate(target, 1):
            curr.append(min(prev[j] + 1, curr[-1] + 1, prev[j - 1] + (x != y)))
        prev = curr
    return prev[-1]


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def percentile(times, pct):
    return sorted(times)[math.ceil(len(times) * pct / 100) - 1]


def report(root):
    groups = defaultdict(list)
    refs = {}
    for path in sorted(root.glob("*.jsonl")):
        model, mode, sessions, index, version, _ = path.name.split(".")
        data = [json.loads(line) for line in path.read_bytes().splitlines()]
        output = [r.get("rows", r.get("lines", r)) for r in data]
        signature = digest(output)
        if refs.setdefault((model, mode), signature) != signature:
            raise ValueError("Different predictions: " + str(path))
        if mode == "check":
            continue
        row = dict(model=model, sessions=sessions, run=index, build=version, digest=signature)
        if mode == "pages":
            for page in data:
                groups[model, sessions].append(dict(row, page=page["name"], boxes=len(page["lines"]),
                                                    totalMs=page["ms"], detMs=page["det"]))
        else:
            item, = data
            lines = item["rows"]
            distances = [edits(line["Expected"], line["result"]["Text"]) for line in lines]
            chars = sum(len(line["Expected"]) for line in lines)
            repeats = 10 if mode == "steady" else 1
            if len(lines) != 176 * repeats or chars != 1035 * repeats or len(item["times"]) != len(lines):
                raise ValueError(path)
            if lines != lines[:176] * repeats:
                raise ValueError("Predictions changed within the run: " + str(path))
            groups[model, sessions].append(dict(row, correct=distances.count(0), edits=sum(distances),
                cerPct=round(100 * sum(distances) / chars, 4), totalMs=item["elapsed"],
                linesPerSecond=round(len(lines) * 1000 / item["elapsed"], 3),
                p50=percentile(item["times"], 50), p95=percentile(item["times"], 95),
                cpuMs=item["cpuMs"], peakMiB=round(item["peak"] / 2**20, 3), allocated=item["allocated"]))
    if not groups:
        print(root, "checks", len(refs))
        return
    with root.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(groups.values()))[0], lineterminator="\n")
        writer.writeheader()
        for key, items in groups.items():
            writer.writerows(items)
            if "page" in items[0] or {i["build"] for i in items} != {"A", "B"}:
                continue
            print(*key, len(items), "runs", end=" ")
            for col in ("linesPerSecond", "p50", "p95", "cpuMs", "peakMiB"):
                a, b = [median(i[col] for i in items if i["build"] == build) for build in "AB"]
                print(f"{col} {a:.2f}->{b:.2f} ({100*b/a-100:+.1f}%)", end=" ")
            print()


for source in sys.argv[1:]:
    report(Path(source))
