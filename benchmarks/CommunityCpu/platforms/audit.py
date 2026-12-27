"""Audit completed platform replays. Keep each OS and build comparison separate."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize import BENCH, LAB, REF, aggregate, index_report, metrics, read_csv, save

sys.path.insert(0, str(BENCH / "Embedding.Cpu"))
sys.path.insert(0, str(BENCH / "VisionCpu"))
from run import models
from compare_boxes import compare

ROOT = LAB / "p2"
EMBED = models[:6]
experiments = {
    "paired": ("base", "ort", "candidate"),
    "windows": ("jit", "aot"),
    "pool": ("aot", "managed"),
    "candidate": ("jit", "managed", "new-aot", "new-jit"),
}


def vectors(path, size=100):
    rows = read_csv(path / "output.csv")
    if len(rows) != size or len({r["key"] for r in rows}) != size:
        raise ValueError(path)
    meta = [(r["key"], r["tokens"], r["truncated"].lower(), r["dim"]) for r in rows]
    values = np.fromfile(path / "output.bin", "<f4").reshape(size, int(rows[0]["dim"]))
    return rows, meta, values


def embedding(task, d, base, key, checks, input_turn=None, workload="query1", repeat=1):
    group, engine, turn = key
    count = 32 if workload == "doc4" else 100
    size = count * repeat
    rows, meta, values = vectors(d, size)
    frozen = LAB / "embedding" / task / workload / f"maomi-{turn if input_turn is None else input_turn}"
    _, original, _ = vectors(frozen, count)
    if repeat > 1:
        original = [(f"{i}-{k}", *fields) for i in range(repeat) for k, *fields in original]
    _, expected, ref = vectors(base, size)
    if meta != original or meta != expected:
        raise ValueError(f"Token counts, dimensions or input order changed in {d}")
    a, b = values.astype("d"), ref.astype("d")
    cosine = (a*b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    if not np.isfinite(cosine).all() or np.abs(a-b).max() >= 1e-5:
        raise ValueError(d)
    if engine not in ("ort", "ov") and values.tobytes() != ref.tobytes():
        raise ValueError(f"FP32 mismatch: {d}")
    checks.append(dict(workload=group, engine=engine, turn=turn, reference=base.name,
                       bitwise_rows=int((values.view("u4") == ref.view("u4")).all(1).sum()),
                       min_cosine=float(cosine.min()), max_abs=float(np.abs(a-b).max())))
    if (d / "summary.json").is_file():
        s = json.loads((d / "summary.json").read_bytes())
    else:
        row, = read_csv(d / ("time.csv" if (d / "time.csv").exists() else "run.log"))
        s = {k: float(v) for k, v in row.items()}
    times = [float(r["end"])-float(r["start"]) for r in rows]
    return metrics(*key, times, s["ms"]/1000, s["cpu"], s["peak"]*2**20, s["loadMs"], s["first"], size)


def yolo(d, base, key, checks):
    group, engine, turn = key
    s = json.loads((d / "summary.json").read_bytes())
    rows = read_csv(d / "samples.csv")
    if (s["decoder"] != "skia" or len({r["file"] for r in rows}) != 100 or
            [r["file"] for r in rows] != [r["file"] for r in read_csv(base / "samples.csv")]):
        raise ValueError(d)
    out = d.parent.parent / "iou" / d.name
    compare(base, d, out)
    result = json.loads((out / "summary.json").read_bytes())["0.25"]
    if result["images"] != 100 or result["unmatched_old"] or result["unmatched_new"]:
        raise ValueError(d)
    if engine == "candidate" and (result["max_confidence"] or result["max_xywh"]):
        raise ValueError(d)
    checks.append(dict(engine=engine, turn=turn, **result))
    return metrics(*key, [float(r["ms"]) for r in rows], s["seconds"], s["cpuMs"],
                   s["peakBytes"], s["loadMs"], s["firstMs"], s["samples"])


def marian(d, base, key, checks, filtered_base=False):
    group, engine, turn = key
    manifest = {}
    for line in (REF / "data/dev.en-zh.jsonl").read_bytes().splitlines():
        sample = json.loads(line)
        manifest[sample["id"]] = sample
    path, = d.rglob("*.json")
    s = json.loads(path.read_bytes())["summary"]
    if (s["success"], s["clients"], s["affinity"], s["cores"], s["beam"]) != (100, 8, 85, 4, 1):
        raise ValueError(d)
    if engine == "ct2":
        if s["ct2"] != "4.9.3" or s["computeType"] != "float32":
            raise ValueError(d)
    elif s["adapter"] != ("FilteredAdapter" if engine == "candidate" or filtered_base else "BatchedAdapter") or s["remainingBudget"]:
        raise ValueError(d)
    rows = index_report(path, manifest, int(turn))
    ref = index_report(base / "results.json", manifest, int(turn))
    matches = {k: sum(rows[i]["output"][k] == ref[i]["output"][k] for i in manifest)
               for k in ("text", "ids", "generated", "limit", "sourceTokens", "inputTokens")}
    if min(matches.values()) != 100:
        raise ValueError((d, matches))
    checks.append(dict(engine=engine, turn=turn, assembly=s["assembly"], **matches))
    return metrics(*key, [r["ms"] for r in rows.values()], s["seconds"], s["cpuMs"], s["peak"],
                   s["loadMs"], s["firstMs"], s["success"])


def tiny(root=ROOT / "detected", report="platforms/tiny.csv"):
    checks = []
    for name in ("ort", "candidate"):
        rows = json.loads((root / (name + ".json")).read_bytes())
        if [r["page"] for r in rows] != list(range(100)):
            raise ValueError(name)
        checks.append(dict(engine=name, elements=len(rows)*640*640, max_abs=max(r["max_abs"] for r in rows),
                           bit_differences=sum(r["bit_differences"] for r in rows),
                           threshold_changes=sum(r["threshold_changes"] for r in rows)))
    if any(row["bit_differences"] for row in checks if row["engine"] == "candidate"):
        raise ValueError("Tiny probability mismatch")
    save(report, checks)
    for label in ("default", "jit"):
        versions = ["base", "candidate"]
        if label == "jit":
            versions.append("ort")
        for name in versions:
            for turn in "012":
                d = root / label / f"{name}-{turn}"
                s = json.loads((d / "summary.json").read_bytes())
                rows = [json.loads(line) for line in (d / "rows.jsonl").read_bytes().splitlines()]
                ref = (LAB / f"det/stock-{turn}/rows.jsonl").read_bytes().splitlines()
                if ([r["id"] for r in rows] != [json.loads(line)["id"] for line in ref]
                        or any(r["error"] for r in rows) or not (d / "done").is_file()):
                    raise ValueError(d)
                args = f"amd-tiny/{label}", name, turn, [r["ms"] for r in rows]
                if name == "ort":
                    yield metrics(*args, s["wall_ms"]/1000, s["cpu_ms"], s["peak_rss"],
                                  s["load_with_import_ms"], s["first_ms"], s["success"])
                else:
                    if (s["permits"], s["workers"], s["remaining"]) != (4, 4, 0):
                        raise ValueError(d)
                    yield metrics(*args, s["seconds"], s["cpuMs"], s["peak"], s["loadMs"],
                                  s["firstMs"], s["success"])


def audit():
    rounds, emb, mt, boxes = [], [], [], []
    for label, engines in experiments.items():
        tasks = EMBED + (["marian", "yolo"] if label == "paired" else [])
        for task in tasks:
            folder = ROOT / label / task
            for turn in ("0", "1", "2"):
                base = folder / f"{engines[0]}-{turn}"
                for name in engines:
                    engine = "ct2" if task == "marian" and name == "ort" else name
                    key = f"{label}/{task}", engine, turn
                    d = folder / f"{engine}-{turn}"
                    if not (d / "done").exists():
                        raise FileNotFoundError(d)
                    if task == "yolo":
                        row = yolo(d, base, key, boxes)
                    elif task == "marian":
                        row = marian(d, base, key, mt)
                    else:
                        row = embedding(task, d, base, key, emb)
                    rounds.append(row)
    rounds.extend(tiny())
    for row in rounds:
        row["load_plus_first_ms"] = row["load_ms"] + row["first_ms"]
    for name, data in [("rounds", rounds), ("medians", aggregate(rounds)), ("vectors", emb),
                       ("marian", mt), ("yolo", boxes)]:
        save(f"platforms/{name}.csv", data)
    print(len(rounds), sum(r["n"] for r in rounds))


if __name__ == "__main__":
    audit()
