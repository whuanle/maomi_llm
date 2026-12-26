"""Pool measured row latencies across paired Small Safetensors runs."""
import csv
import json
import math
import sys
from pathlib import Path

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["dataset", "sessions", "build", "runs", "lines", "linesPerSecond", "p95", "p99", "maxMs"])
reference = None
for folder in map(Path, sys.argv[1:]):
    model = "pp-ocrv6-small-rec-safetensors"
    for sessions in (1, 4):
        pairs = {}
        for version in "AB":
            paths = list(folder.glob(f"{model}.*.{sessions}.*.{version}.jsonl"))
            pairs[version] = {p.stem[:-1]: p for p in paths}
        if pairs["A"].keys() != pairs["B"].keys() or not pairs["A"] and sessions == 4:
            raise ValueError(f"Missing run in {folder}")
        for version, paths in pairs.items():
            if not paths:
                continue
            times = []
            elapsed = 0
            for path in paths.values():
                run = json.loads(path.read_bytes())
                copies = 10 if ".steady." in path.name else 1
                if reference is None:
                    reference = run["rows"][:176]
                if len(run["times"]) != 176 * copies or run["rows"] != reference * copies:
                    raise ValueError(f"Unexpected predictions in {path}")
                times.extend(run["times"])
                elapsed += run["elapsed"]
            times.sort()
            n = len(times)
            writer.writerow([folder.name, sessions, version, len(paths), n, round(n * 1000 / elapsed, 3),
                             times[math.ceil(n * .95) - 1], times[math.ceil(n * .99) - 1], times[-1]])
