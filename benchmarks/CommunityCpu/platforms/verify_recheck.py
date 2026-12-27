"""Recompute the Windows community comparisons from fresh process traces."""
import json
from pathlib import Path

from recheck import LAB, OUT, jobs
from compare import calculate
from summarize import aggregate, embedding, read_csv, save, vision

folder = Path(__file__).resolve().parent / "recheck"
folder.mkdir(exist_ok=True)
expected = set()
for job, engines in jobs():
    for turn in "012":
        for engine in engines:
            d = OUT / job / f"{engine}-{turn}"
            expected.add(d / "done")
            if not (d / "done").is_file():
                raise FileNotFoundError(d)
            if job == "det":
                s = json.loads((d / "summary.json").read_bytes())
                if s["workers"] != 4 or s.get("permits", 4) != 4 or s.get("remaining", 0):
                    raise ValueError(d)
            elif job == "yolo":
                def predictions(path):
                    rows = [json.loads(line) for line in (path / "boxes.jsonl").read_bytes().splitlines()]
                    return [(r["File"], r["Boxes"]) for r in rows]
                if predictions(d) != predictions(LAB / job / d.name):
                    raise ValueError(d)
            elif engine == "maomi":
                if (d / "output.bin").read_bytes() != (LAB / job / d.name / "output.bin").read_bytes():
                    raise ValueError(d)
if set(OUT.rglob("done")) != expected:
    raise ValueError("Unexpected extra jobs")
rounds = list(vision("det", OUT)) + list(vision("yolo", OUT))
rounds.extend(embedding(OUT, folder / "vectors.csv"))
if any(float(r["max_abs"]) >= 1e-5 for r in read_csv(folder / "vectors.csv")):
    raise ValueError("Community vector mismatch")
save(folder / "rounds.csv", rounds)
save(folder / "medians.csv", aggregate(rounds))
pairs = list(calculate(folder))
save(folder / "pairs.csv", pairs)
print(len(rounds), sum(r["n"] for r in rounds), len(pairs))
