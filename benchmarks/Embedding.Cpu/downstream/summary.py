"""Recompute medians of round statistics from the downstream CSV records."""
import csv
import math
from pathlib import Path
from statistics import mean, median

root = Path(__file__).parent
def rows(name):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

build, queries = rows("build.csv"), rows("queries.csv")
assert len(build) == 3 and len(queries) == 600
groups = [[row for row in queries if row["round"] == str(i)] for i in range(3)]
assert all(len({row["query"] for row in group}) == 200 for group in groups)
for rank in ("exact_top10", "bm25_top10", "rrf_top10", "ivf_top10"):
    assert all({row["query"]: row[rank] for row in g} == {row["query"]: row[rank] for row in groups[0]}
               for g in groups)
with (root / "summary.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["language", "metric", "round0", "round1", "round2", "median", "min", "max"])
    def log(lang, key, values):
        writer.writerow([lang, key, *(round(x, 6) for x in [*values, median(values), min(values), max(values)])])
    for key in list(build[0])[1:]:
        log("all", key, [float(b[key]) for b in build])
    for lang in ["all", "zh", "en"]:
        subset = [[x for x in g if lang in ("all", x["lang"])] for g in groups]
        for key in ["embed_ms", "exact_ms", "bm25_ms", "rrf_ms", "ivf_ms", "candidates",
                    "ivf_overlap10", "exact_recall10", "bm25_recall10", "rrf_recall10", "ivf_recall10"]:
            series = [[float(r[key]) for r in g] for g in subset]
            log(lang, key + "_mean", [mean(v) for v in series])
            if key.endswith("_ms"):
                log(lang, key + "_p95", [sorted(v)[math.ceil(.95 * len(v)) - 1] for v in series])
