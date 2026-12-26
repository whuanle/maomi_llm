"""Generate auditable summary tables without modifying any replay."""

from statistics import median
from collections import defaultdict
import csv
import hashlib
import json
import sys
import zipfile
from replay import exp


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(name, data):
    with (exp / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def micro():
    versions = ["base", "tile", "align", "reuse"]
    groups = defaultdict(lambda: defaultdict(list))
    digests = defaultdict(set)
    for v in versions:
        for row in read(exp / f"{v}-micro.csv"):
            key = tuple(row[k] for k in ("width", "rows", "cols", "fold"))
            groups[key][v].append(float(row["ms"]))
            digests[key].add(row["sha256"])
    assert len(groups) == 49
    results = []
    for key, measurements in groups.items():
        assert len(digests[key]) == 1 and all(
            len(measurements[v]) == 5 for v in versions
        )
        results.append(
            dict(zip(("width", "rows", "cols", "fold"), key))
            | {v: median(measurements[v]) for v in versions}
        )
    write("micro.csv", results)


def summarize(tag):
    groups = defaultdict(list)
    for row in read(exp / f"{tag}-rounds.csv"):
        groups[row["model"], row["mode"], row["version"]].append(row)
    out = []
    for (model, mode, v), rows in groups.items():
        seconds = [float(x["ms"]) / 1000 for x in rows]
        p95 = median(float(x["p95"]) for x in rows)
        mid = median(seconds)
        baseline = groups[model, mode, "base"]
        ratio = median(float(x["ms"]) for x in rows) / median(
            float(x["ms"]) for x in baseline
        )
        tail = p95 / median(float(x["p95"]) for x in baseline)
        out.append(
            dict(
                model=model,
                mode=mode,
                version=v,
                n=len(rows),
                s=round(mid, 4),
                minimum=round(min(seconds), 4),
                maximum=round(max(seconds), 4),
                requestsPerSec=round(int(rows[0]["requests"]) / mid, 3),
                tokensPerSec=round(int(rows[0]["tokens"]) / mid, 3),
                deltaPct=round((ratio - 1) * 100, 2),
                p95=round(p95, 3),
                p95DeltaPct=round((tail - 1) * 100, 2),
                cpuSeconds=round(median(float(x["cpu"]) for x in rows) / 1000, 3),
                maxPeakMiB=round(max(float(x["peakMiB"]) for x in rows), 2),
            )
        )
    write(f"{tag}-summary.csv", out)
    groups = defaultdict(list)
    for row in read(exp / f"{tag}-duration.csv"):
        n = int(row["tokens"])
        lo = next(i for i in [384, 192, 128, 0] if n >= i)
        groups[row["model"], row["version"], lo].append((n, float(row["work_ms"])))
    out = []
    for (model, v, lo), rows in sorted(groups.items()):
        tokens = sum(n for n, t in rows)
        ms = sum(t for n, t in rows)
        out.append(
            dict(
                model=model,
                version=v,
                minTokens=lo,
                requests=len(rows),
                tokens=tokens,
                msPerToken=round(ms / tokens, 4),
                medianWorkMs=round(median(t for n, t in rows), 3),
            )
        )
    write(f"{tag}-length.csv", out)


def archive(tags):
    files = [*exp.glob("*-micro.csv"), exp / "documents.json", exp / "long.json"]
    for name, count in [("documents", 10), ("long", 6)]:
        data = json.loads((exp / f"{name}.json").read_text())
        assert data["Passed"] == count and not data["Failed"]
        dll = exp / "reuse/Maomi.LLM.Runtime.Embedding.JevEmbed.dll"
        assert (
            data["PackageHash"] == "dll:" + hashlib.sha256(dll.read_bytes()).hexdigest()
        )
    for tag in tags:
        files.extend(sorted((exp / tag).glob("*.*")))
    with zipfile.ZipFile(
        exp / "records.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(exp))


if __name__ == "__main__":
    micro()
    for tag in sys.argv[1:]:
        if tag != "repeat":
            summarize(tag)
    archive(sys.argv[1:])
