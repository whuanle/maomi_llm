"""Collect measured cells. No interpolation, best-of selection or silent HTTP retries."""
import csv
import json
from pathlib import Path
import re
from statistics import median

import numpy as np

root = Path("artifacts")
out = Path(__file__).parent / "results"
out.mkdir(exist_ok=True)


def save(name, rows):
    if not rows:
        return
    with (out / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    return json.loads(path.read_bytes())


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def detections():
    results = []
    for suite in ["windows-v4", "windows-final", "windows-1000", "amd-v2", "amd-v4", "amd-final",
                  "amd-accept", "windows-accept", "jpeg-final", "amd-reuse", "windows-reuse",
                  "amd-adapter", "win-adapter", "windows-limits", "amd-four", "amd-limits", "win-concurrency", "win-release", "amd-release",
                  "win-dual", "win-serial"]:
        for path in sorted((root / suite).glob("*/summary.json")):
            info = read(path)
            name = path.parent.name
            match = re.fullmatch(r"(\w+)-c(\d+)-w(\d+)-r(\d+)", name)
            variant, cpus, workers, turn = match.groups() if match else (
                name.split("-")[0], 4, info["workers"], name.split("-")[-1])
            rows = csv_rows(path.with_name("samples.csv"))
            n = len(rows)
            if n != info["samples"] or n != len({r["file"] for r in rows}):
                raise ValueError(path)
            times = [float(r["ms"]) for r in rows]
            row = dict(suite=suite, engine=variant, cpus=cpus, workers=workers, threads=info["threads"], turn=turn,
                       n=n, fps=info["fps"], seconds=info["seconds"], load_ms=info["loadMs"],
                       create_ms=info["sessionMs"], first_ms=info["firstMs"], cpu_ms=info["cpuMs"] / n,
                       allocated=info["allocatedBytes"] / n, peak_rss=info["peakBytes"],
                       controlled_peak=info["controlledPeak"], gc0=info["gc"][0],
                       gc1=info["gc"][1], gc2=info["gc"][2], scaled=info["scaled"])
            for q in [50, 95, 99]:
                row[f"p{q}"] = np.percentile(times, q, method="inverted_cdf")
            for phase in ["decode_ms", "pre_ms", "infer_ms", "post_ms"]:
                row[phase] = median(float(r[phase]) for r in rows)
            results.append(row)
    save("detection.csv", results)


def scores():
    folders = ["baseline/full", "win-full", "managed-full", "ort-full", "final-full",
               "accept-full", "win-accept-full", "win-check/adapter-c4-w4-r0", "jpeg-final/turbo-0", "jpeg-final/scaled-0"]
    save("quality.csv", [dict(run=folder, **read(root / folder / "accuracy.json")) for folder in folders
                         if (root / folder / "accuracy.json").exists()])
    drift = []
    for file in sorted(root.glob("diff-*/summary.json")):
        for confidence, data in read(file).items():
            drift.append(dict(run=file.parent.name, confidence=confidence, **data))
    save("boxes.csv", drift)


def http():
    rows = []
    csv.field_size_limit(16 << 20)
    for suite in ["http-amd", "http-amd-mixed", "http-win", "http-win-mixed", "http-overload",
                  "http-prepool", "http-verified", "http-verified-mixed", "http-multi", "http-pair"]:
        for path in sorted((root / suite).glob("s*-r*/c*.json")):
            cell = read(path)
            data = csv_rows(path.with_suffix(".csv"))
            startup = read(path.with_name("startup.json"))
            n = cell["images"]
            if len({item["name"] for item in data[:n]}) != n:
                raise ValueError(path)
            successes = [row for row in data[:n] if row["status"] == "200"]
            if len(successes) != cell["success"]:
                raise ValueError(path)
            boxes = sum(len(json.loads(row["body"])["boxes"]) for row in successes)
            videos = data[n:]
            completed = []
            for movie in videos:
                last = json.loads(movie["body"].splitlines()[-1])
                if movie["status"] != "200" or last["kind"] != "complete":
                    raise ValueError(path)
                completed.append(last["statistics"])
            status = cell.pop("status")
            rows.append(dict(suite=suite, **cell, busy=status.get("429", 0),
                             other=n - len(successes) - status.get("429", 0),
                             boxes=boxes, ready_ms=startup["ready_ms"], first_ms=startup["warm"][0]["ms"],
                             videos=len(videos),
                             video_processed=sum(v["framesProcessed"] for v in completed) if videos else "",
                             video_ms=max((float(v["ms"]) for v in videos), default=""),
                             video_remaining=sum(v["currentOwnedBytes"] for v in completed) if videos else ""))
    save("http.csv", rows)


if __name__ == "__main__":
    detections()
    scores()
    http()
    save("raw.csv", csv_rows(root / "reference-final/raw-accept.csv"))
    save("raw-initial.csv", csv_rows(root / "reference/raw-accept.csv"))
    save("layers.csv", csv_rows(root / "kernel/ablation-layers.csv"))
    save("rtsp-memory.csv", csv_rows(root / "video/soak-w4/w4-detect-1080p-1x25-r1/memory.csv"))
