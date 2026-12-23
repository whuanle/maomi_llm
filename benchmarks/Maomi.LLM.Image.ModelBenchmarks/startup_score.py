"""Check output against the preceding sequential benchmark and recompute startup.csv."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1])
repeats = 3 if "--steady" in sys.argv else 1
reports = root / "reports"


def manifest(name):
    return dict(line.rsplit(" ", 1) for line in (reports / name).read_text().splitlines())


def values(rows):
    return [(r["Id"], r["Text"], r["CharacterIds"], r["Scores"], r["Confidence"]) for r in rows]


def p95(times):
    return sorted(times)[math.ceil(.95 * len(times)) - 1]


inputs = manifest("intel-inputs.txt")
assert inputs == manifest("amd-inputs.txt")
assert inputs["models/rec-f32.gguf"] == "746e754d7e22c53661708a8e620f1c44d6da8d4fc963dd8281271db0b12300e7"
labels = {}
for path in sorted((root / "images/ocr-native").glob("*.txt")):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == inputs[path.relative_to(root).as_posix()]
    labels[path.stem] = path.read_text(encoding="utf-8")
assert set(labels) == {Path(name).stem for name in inputs if name.endswith(".jpg")}
assert len(labels) == 176
assert manifest("intel-builds.txt") == manifest("amd-builds.txt")
cross_host = {}
with (root / ("steady.csv" if repeats > 1 else "startup.csv")).open("w", newline="", encoding="utf-8") as f:
    table = csv.writer(f)
    table.writerow(["cpu", "mode", "build", "cold_ms", "cold_plus_first_ms", "first_lines_s",
                    "first_p50_ms", "first_p95_ms", "repeat_lines_s", "repeat_p50_ms", "repeat_p95_ms",
                    "peak_MiB", "reserved_MiB", "first_allocated_B_line", "exact"])
    for host in ("intel", "amd"):
        builds = manifest(f"{host}-builds.txt")
        changed = {key[7:] for key, digest in builds.items()
                   if key.startswith("before/") and builds["final/" + key[7:]] != digest}
        assert changed == {"Maomi.LLM.Runtime.dll", "Maomi.LLM.Runtime.Ocr.PaddleCtc.dll"}
        ref = json.loads((root / "reference" / f"{host}-native-single-0.json").read_bytes())
        reference = values(ref["Rows"])
        assert ref["Mode"] == "single" and [x[0] for x in reference] == list(labels)
        for key, text, ids, *_ in reference:
            assert cross_host.setdefault(key, (text, ids)) == (text, ids)
        exact = sum(text == labels[key] for key, text, *_ in reference)
        for mode in ("8", "4", "single"):
            for variant in ("before", "final"):
                runs = [json.loads((reports / f"{host}-{mode}-{variant}-{r}.json").read_bytes())
                        for r in range(4)]
                first, repeated = [], []
                for run in runs:
                    workers = 1 if mode == "single" else int(mode)
                    assert run["Mode"] == mode and run["PeakWorkers"] == run["Workers"] == workers
                    assert run["Warmup"] == max(4, 2 * run["Workers"])
                    assert run.get("RepeatedBatches", 1) == repeats
                    assert run["Count"] == len(labels) and len(run["RepeatedMs"]) == len(labels) * repeats
                    assert values(run["Rows"]) == reference, (host, mode, variant)
                    first.extend(row["Ms"] for row in run["Rows"])
                    repeated.extend(run["RepeatedMs"])
                metrics = [median(r["ColdMs"] for r in runs),
                           median(r["ColdMs"] + 1000 * r["Seconds"] for r in runs),
                           median(r["LinesPerSecond"] for r in runs), median(first), p95(first),
                           median(r["Count"] * repeats / r["RepeatedSeconds"] for r in runs),
                           median(repeated), p95(repeated),
                           median(r["PeakWorkingSet"] for r in runs) / 2**20,
                           median(r["ReservedBytes"] for r in runs) / 2**20,
                           median(r["AllocatedBytesPerLine"] for r in runs)]
                row = [host, mode, variant, *(round(x, 3) for x in metrics), exact]
                table.writerow(row)
                print(*row)
print("All 48 runs match their sequential references, including binary32 scores and confidence.")
