"""Recompute each percentile within a run before taking the median across runs."""
import csv
import json
import math
import statistics
import sys
from collections import defaultdict

import numpy as np

from matrix import BENCH, HERE, LAB
from translation import PYTHON, REF

sys.path.insert(0, str(REF))
sys.path.append(str(PYTHON.parents[1] / "Lib/site-packages"))
from score import index_report, score


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def save(name, rows):
    if not rows:
        raise ValueError(name)
    with (HERE / name).open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 13 if k in ("min_cosine", "max_abs") else 7)
                             if isinstance(v, float) else v for k, v in row.items()})


def metrics(group, engine, turn, times, seconds, cpu, peak, load, first, success):
    ordered = sorted(times)
    n = len(ordered)
    if not n or n != success or not all(0 < t < math.inf for t in ordered):
        raise ValueError((group, engine, turn, n, success))
    return dict(workload=group, engine=engine, turn=turn, n=n, seconds=seconds,
                rate=n / seconds, p50_ms=ordered[math.ceil(n * .5) - 1],
                p95_ms=ordered[math.ceil(n * .95) - 1], cpu_ms=cpu / n, cores=cpu / 1000 / seconds,
                peak_MiB=peak / 2**20, load_ms=load, first_ms=first)


def vision(group, lab=LAB):
    for done in sorted((lab / group).glob("*/done")):
        d = done.parent
        engine, turn = d.name.rsplit("-", 1)
        if turn == "3":
            continue
        s = json.loads((d / "summary.json").read_bytes())
        if group in ("yolo", "raw"):
            rows = read_csv(d / "samples.csv")
            if len({r["file"] for r in rows}) != 100:
                raise ValueError(d)
            times = [float(r["ms" if group == "yolo" else "infer_ms"]) for r in rows]
            yield metrics(group, engine, turn, times, s["seconds"], s["cpuMs"], s["peakBytes"],
                          s["loadMs"], s.get("firstMs"), s["samples"])
        else:
            rows = [json.loads(line) for line in (d / "rows.jsonl").read_bytes().splitlines()]
            names = [json.loads(line)["id"] for line in (lab / group / f"stock-{turn}/rows.jsonl").read_bytes().splitlines()]
            if [r["id"] for r in rows] != names or any(r["error"] for r in rows):
                raise ValueError(d)
            times = [row["ms"] for row in rows]
            if "wall_ms" in s:
                yield metrics(group, engine, turn, times, s["wall_ms"]/1000, s["cpu_ms"], s["peak_rss"],
                              s["load_with_import_ms"], s["first_ms"], s["success"])
            else:
                yield metrics(group, engine, turn, times, s["seconds"], s["cpuMs"], s["peak"],
                              s["loadMs"], s["firstMs"], s["success"])


def translation():
    quality = []
    for folder in sorted((LAB / "translation").iterdir()):
        pair = folder.name[-5:]
        path = REF / f"data/dev.{pair}.jsonl"
        data = [json.loads(line) for line in path.read_bytes().splitlines()]
        manifest = {r["id"]: r for r in data}
        for done in sorted(folder.glob("*/done")):
            engine, turn = done.parent.name.rsplit("-", 1)
            report, = [f for f in done.parent.rglob("*.json") if f.name != "command.json"]
            s = json.loads(report.read_bytes())["summary"]
            rows = index_report(report, manifest, int(turn))
            base = index_report(folder / f"maomi-{turn}/results.json", manifest, int(turn))
            result = score(report, rows, manifest, pair[-2:])
            same = sum(rows[k]["output"]["text"] == base[k]["output"]["text"] for k in manifest)
            quality.append(dict(workload=folder.name, engine=engine, turn=turn, ok=s["success"],
                                exact_vs_single_or_batched_adapter=same, bleu=result["bleu"], chrf=result["chrf"],
                                generated=sum(row["output"]["generated"] for row in rows.values())))
            yield metrics(folder.name, engine, turn, [row["ms"] for row in rows.values()],
                          s["seconds"], s["cpuMs"], s["peak"], s["loadMs"], s["firstMs"], s["success"])
    save("translation-checks.csv", quality)


def embedding(lab=LAB, checks="embedding-checks.csv"):
    quality = []
    for done in sorted((lab / "embedding").glob("*/*/*/done")):
        d = done.parent
        engine, turn = d.name.rsplit("-", 1)
        group = d.parent.parent.name + "/" + d.parent.name
        native = d.parent / f"maomi-{turn}"
        if d.parent.name == "batch8":
            native = d.parent.parent / "query4" / f"maomi-{turn}"
        rows = read_csv(d / "output.csv")
        base = read_csv(native / "output.csv")
        if len(rows) != (32 if "doc" in group else 100) or len({r["key"] for r in rows}) != len(rows):
            raise ValueError(d)
        def metadata(records):
            return [(r["key"], r["tokens"], r["truncated"].lower(), r["dim"]) for r in records]
        if metadata(rows) != metadata(base):
            raise ValueError(f"Input or token mismatch: {d}")
        def vectors(folder):
            return np.fromfile(folder / "output.bin", "<f4").astype("d").reshape(len(rows), int(rows[0]["dim"]))
        a, b = vectors(native), vectors(d)
        cosine = (a*b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        if not np.isfinite(cosine).all():
            raise ValueError(d)
        quality.append(dict(workload=group, engine=engine, turn=turn, n=len(rows),
                            truncated=sum(r["truncated"].lower() == "true" for r in rows),
                            min_cosine=float(cosine.min()), max_abs=float(np.abs(a-b).max())))
        if engine in ("maomi", "default"):
            s = {k: float(v) for k, v in read_csv(d / "run.log")[0].items()}
        else:
            s = json.loads((d / "summary.json").read_bytes())
        yield metrics(group, engine, turn, [float(r["end"])-float(r["start"]) for r in rows],
                      s["ms"]/1000, s["cpu"], s["peak"]*2**20, s["loadMs"], s["first"], len(rows))
    save(checks, quality)


def aggregate(rows, turns="012"):
    groups = defaultdict(list)
    for row in rows:
        groups[row["workload"], row["engine"]].append(row)
    result = []
    for (name, engine), trials in sorted(groups.items()):
        if sorted(row["turn"] for row in trials) != sorted(turns):
            raise ValueError(f"Missing trial: {name}/{engine}")
        med = dict(workload=name, engine=engine)
        for key in list(trials[0])[3:]:
            values = [t[key] for t in trials]
            med[key] = statistics.median(values) if None not in values else None
        rates = [t["rate"] for t in trials]
        med.update(rate_min=min(rates), rate_max=max(rates))
        result.append(med)
    return result


if __name__ == "__main__":
    rounds = [row for group in ("yolo", "raw", "rec", "det") for row in vision(group)]
    rounds.extend(translation())
    rounds.extend(embedding())
    summary = aggregate(rounds)
    save("rounds.csv", rounds)
    save("medians.csv", summary)
