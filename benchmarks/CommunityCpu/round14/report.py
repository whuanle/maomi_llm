"""Audit SMALL-100 fresh-process timings produced by round13/measure.py and http13.py."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(sys.argv[1])
HERE = Path(__file__).resolve().parent
runs = []
groups = defaultdict(list)


def save(name, rows):
    with (HERE / name).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: round(value, 3) if isinstance(value, float) else value
                             for key, value in row.items()})


def measure(host, sample, cycle, engine, path):
    report = json.loads(path.read_bytes())
    stats = report.get("summary", report)
    rows = report["results"]
    count = len(rows)
    expected = {"default": 8, "http": 8, "replay": 100}.get(sample, 1)
    if count != expected or stats.get("success", count) != count:
        raise ValueError(path)
    if engine == "ct2":
        if (stats["computeType"], stats["ct2"], stats["clients"], stats["workers"], stats["intra"]) != (
                "float32", "4.9.3", 1, 1, 4):
            raise ValueError(path)
    elif sample == "http":
        if stats["clients"] != 1 or any(r["status"] != 200 for r in rows):
            raise ValueError(path)
    elif stats["workers"] != 4:
        raise ValueError(path)

    first = stats["first"]
    load = stats["readyMs"] if sample == "http" else stats["loadMs"]
    latency = first["ms"] if sample == "http" else stats["firstMs"]
    values = dict(loadMs=load, firstMs=latency, totalMs=load+latency,
                  startupCpuMs=stats.get("startupCpuMs", ""), peakMiB=stats["peak"] / 2**20,
                  firstPeakMiB=stats["firstPeak"] / 2**20 if "firstPeak" in stats else "",
                  warmCount=count, warmRate=stats["rate"], warmCpuMsPerRow=stats["cpuMs"]/count)
    groups[host, sample, engine].append(values)
    runs.append(dict(host=host, sample=sample, engine=engine, cycle=cycle, **values,
                     sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    outputs = [(r["id"], r.get("output", r)["text"]) for r in rows]
    cold = first if isinstance(first, str) else first["text"]
    if not cold or len(dict(outputs)) != count or not all(text for _, text in outputs):
        raise ValueError(path)
    return cold, outputs


def compare(host, sample, cycle, versions):
    reference = None
    for engine in versions:
        if sample == "http":
            path = ROOT / host / f"http-{engine}-{cycle}-c1.json"
        else:
            path, = (ROOT / host / "api").glob(f"*-{cycle}/{engine}/*.json")
        result = measure(host, sample, cycle, engine, path)
        if reference is None:
            reference = result
        elif reference != result:
            raise ValueError(f"First text, row order or output changed in {path}")


for platform in ("win", "linux"):
    for group, turns in (("default", range(6)), ("short", range(9, 12)), ("long", range(12, 15))):
        for turn in turns:
            compare(platform, group, turn, ["base", "final", "ct2"])
    for turn in (20, 21):
        compare(platform, "replay", turn, ["base", "final"])
    for turn in range(80, 83):
        variants = ["base", "ahead" if platform == "win" else "prefetch", "token", "plain", "index", "ct2"]
        compare(platform, "probe", turn, variants)
for turn in range(4):
    compare("win", "http", turn, ["base", "final"])

summary = []
for (host, sample, engine), rows in groups.items():
    stats = {key: median(row[key] for row in rows) if rows[0][key] != "" else "" for key in rows[0]}
    summary.append(dict(host=host, sample=sample, engine=engine, rounds=len(rows), **stats))
save("rounds.csv", runs)
save("medians.csv", summary)
print(len(runs), "launches,", sum(r["warmCount"] for r in runs), "measured follow-ups")
