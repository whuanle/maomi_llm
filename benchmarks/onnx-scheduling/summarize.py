"""Recalculate means of per-process percentiles and aggregate throughput."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys

for filename in sys.argv[1:]:
    groups = defaultdict(list)
    with Path(filename).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[(int(row["interval"]), int(row["minimum"]))].append(row)
    print(filename, "interval minimum p95_ms(hello pair medium limit) req_per_s handoffs")
    assert len(groups) == 4
    for key, rows in groups.items():
        times = {}
        counts = {}
        latencies = []
        for r in rows:
            times[r["process"]] = float(r["total_wall_s"])
            counts[r["process"]] = int(r["handoffs"])
        assert len(times) == 2 and len(rows) == 8
        for name in ("hello", "pair", "medium", "limit"):
            samples = [float(r["p95_ms"]) for r in rows if r["case"] == name]
            assert len(samples) == 2
            latencies.append(mean(samples))
        rate = sum(int(r["runs"]) for r in rows) / sum(times.values())
        print(*key, *(f"{v:.2f}" for v in [*latencies, rate]), sum(counts.values()))
