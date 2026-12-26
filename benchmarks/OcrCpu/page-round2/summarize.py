"""Verify paired per-page reports, then write shareable per-run statistics."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


def aggregate(folder):
    with (folder / "metrics.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    runs = {(row["round"], row["build"]) for row in rows}
    if not rows or len(rows) % 2 or runs != {(r, v) for r in range(len(rows)//2) for v in ("old", "new")}:
        raise ValueError(f"incomplete pairs: {folder}")
    reference = None
    for row in rows:
        name = f"{row['round']}-{row['build']}.json"
        data = json.loads((folder / name).read_bytes())
        samples = [(x["id"], x["hash"]) for x in data["samples"]]
        if reference is None:
            reference = samples
        if samples != reference or len(samples) != data["count"] or len(set(x[0] for x in samples)) != len(samples):
            raise ValueError(name)
        times = sorted(x["ms"] for x in data["samples"])
        if row["rate"] != data["rate"] or row["p95"] != times[math.ceil(.95 * len(times)) - 1]:
            raise ValueError(f"incorrect metrics: {name}")
        yield dict(group=folder.name, mode=data["mode"], count=data["count"], threads=data["threads"],
                   loadMs=data["loadMs"], warmupMs=data["warmupMs"],
                   decodeMs=statistics.median(x["decodeMs"] for x in data["samples"]),
                   p99=times[math.ceil(.99 * len(times)) - 1],
                   sha256=hashlib.sha256(json.dumps(samples).encode()).hexdigest(), **row)


def main(folders):
    data = []
    for arg in folders:
        rows = list(aggregate(Path(arg)))
        data.extend(rows)
        print(Path(arg).name)
        for key in ("rate", "p50", "p95", "parentCpuMs", "allocated", "groupMiB", "outsideWorkerMs"):
            a, b = (statistics.median(x[key] for x in rows if x["build"] == label)
                    for label in ("old", "new"))
            if a:
                print(f"{key:16s} {a:.3f} -> {b:.3f}  {b/a-1:+.1%}")
    with Path("pages.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main(sys.argv[1:])
