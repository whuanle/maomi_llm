"""Validate and summarize both hosts' batch.py reports. Run with the data directory as argument."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1])
reports = root / "reports"
hashes = (reports / "intel-hashes.txt").read_text().splitlines()
assert hashes == (reports / "amd-hashes.txt").read_text().splitlines()
manifest = dict(line.rsplit(" ", 1) for line in hashes)
cross_host = {}
with (root / "batch.csv").open("w", newline="", encoding="utf-8") as f:
    table = csv.writer(f)
    table.writerow(["cpu", "set", "mode", "lines/s", "speedup", "batch_ms", "p50_ms", "p95_ms",
                    "peak_MiB", "reserved_MiB", "allocated_B/line", "exact", "peak_workers"])
    for host in ("intel", "amd"):
        for group in ("native", "large"):
            labels = {}
            for path in sorted((root / "images" / ("ocr-" + group)).glob("*.txt")):
                assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[path.relative_to(root).as_posix()]
                labels[path.stem] = path.read_text(encoding="utf-8")
            assert labels
            reference = None
            for mode in ("single", "1", "2", "4", "8"):
                runs = [json.loads((reports / f"{host}-{group}-{mode}-{r}.json").read_bytes()) for r in range(4)]
                times = []
                for run in runs:
                    assert run["Mode"] == mode and 1 <= run["PeakWorkers"] <= run["Workers"]
                    assert run["Count"] == len(labels) and [x["Id"] for x in run["Rows"]] == list(labels)
                    times.extend(row["Ms"] for row in run["Rows"])
                    values = [(x["Text"], x["CharacterIds"], x["Scores"], x["Confidence"]) for x in run["Rows"]]
                    if reference is None:
                        reference = values
                    assert values == reference, (host, group, mode, "changed output")
                    text_ids = [x[:2] for x in values]
                    assert cross_host.setdefault(group, text_ids) == text_ids
                times.sort()
                def med(key):
                    return median(run[key] for run in runs)
                if mode == "single":
                    baseline = med("LinesPerSecond")
                metrics = [med("LinesPerSecond"), med("LinesPerSecond") / baseline, med("Seconds") * 1000,
                           median(times), times[math.ceil(.95 * len(times)) - 1], med("PeakWorkingSet") / 2**20,
                           med("ReservedBytes") / 2**20, med("AllocatedBytesPerLine")]
                exact = sum(row[0] == truth for row, truth in zip(reference, labels.values()))
                row = [host, group, mode, *(round(v, 3) for v in metrics), exact, min(r["PeakWorkers"] for r in runs)]
                table.writerow(row)
                print(*row)
print("All runs match the per-host sequential reference including binary32 scores and confidence.")
