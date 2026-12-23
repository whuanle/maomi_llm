"""Validate round-two raw evidence and produce the tables used in the report."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "VisionVideo"))
from evidence import capacity_points
from sustained import read_trial
from summarize import camera_results

root = Path("artifacts/round2")
output = Path(__file__).with_name("round2-results")


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(name, data):
    output.mkdir(exist_ok=True)
    with (output / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in data for k in row)))
        writer.writeheader()
        writer.writerows(data)


def require(condition, context):
    if not condition:
        raise ValueError(context)


def box_changes(before, after, expected):
    different = count = 0
    with (before / "boxes.jsonl").open("rb") as a, (after / "boxes.jsonl").open("rb") as b:
        for line, other in zip(a, b, strict=True):
            require(line.split(b'"')[3] == other.split(b'"')[3], after)
            different += line.split(b'"Boxes":')[1].strip() != other.split(b'"Boxes":')[1].strip()
            count += 1
    require(count == expected, after)
    return different


def ab():
    data = []
    for folder in ["final-mix", "qos-mix-ab", "qos-mix8-ab", "qos-all-ab", "linux/ab512-full", "linux/ab10-full"]:
        trials = rows(root / folder / "trials.csv")
        for workers in sorted({r["workers"] for r in trials}):
            subset = [r for r in trials if r["workers"] == workers]
            for turn in range(3):
                pair = [r for r in subset if int(r["turn"]) == turn]
                require(len(pair) == 2 and pair[0]["hash"] == pair[1]["hash"], folder)
            for version in ("base", "current"):
                runs = [r for r in subset if r["build"] == version]
                require(len(runs) == 3, folder)
                data.append(dict(test=folder, workers=workers, build=version, threads=runs[0]["threads"],
                                 count=runs[0]["samples"], **{key: median(float(r[key]) for r in runs)
                                 for key in ["fps", "cpu_ms", "p50", "p95", "p99", "peak_mib"]}))
    save("ab", data)


def video():
    data = []
    for test in ["soak-win2", "soak-win-04", "linux/soak9"]:
        folder = root / test
        cameras = read(folder / "cameras.json")
        require(len(cameras) == (9 if "linux" in test else 1), folder)
        for camera in cameras:
            require(camera["output"] == camera["sent_matches"] and camera["seconds"] >= 600
                    and not any(camera[k] for k in ("CurrentOwnedBytes", "CurrentOwnedFrames",
                                                    "DecodeFailures", "error", "Reconnects")), folder)
            trial = folder / camera["run"]
            frames = rows(trial / f"frames-{camera['camera']}.csv")
            rates = Counter((int(r["sequence"]) - 1) // 30 for r in frames if r["event"] == "Frame")
            complete = camera["FramesRead"] // 30
            counts = [rates[s] for s in range(complete)]
            require(sum(rates.values()) == camera["output"], trial)
            memory = rows(trial / "memory.csv")
            windows = [median(float(r["working_set"]) for r in memory if start <= float(r["seconds"]) < start + 60)
                       / 2**20 for start in [60, 540]]
            data.append(dict(test=test, complete_seconds=complete, min_output_second=min(counts),
                             below_target_seconds=sum(n < (5 if "linux" in test else 25) for n in counts),
                             rss_minute2_mib=windows[0], rss_minute10_mib=windows[1],
                             in_flight=camera["FramesSelected"] - camera["output"] - sum(camera[k] for k in
                                ("FramesDroppedByQueue", "FramesDroppedByAge", "FramesDroppedByReconnect")),
                             **{k: v for k, v in camera.items() if k not in ("source", "gc")}))
    save("soak", data)
    phase = [c for path in sorted((root / "linux/phase10").glob("*/summary.json"))
             for c in read_trial(path.parent)]
    require(len(phase) == 30, "phase10")
    for c in phase:
        c["suite"] = "stagger-20ms"
    save("phase", list(capacity_points(phase)))
    sync = rows(root / "linux/capacity/sustained-points.csv")
    require(len(sync) == 8 and all(r["rounds"] == "3" for r in sync), "sync")
    save("capacity", sorted(sync, key=lambda r: (int(r["height"]), int(r["streams"]))))


def bulk_image():
    folder = root / "image/intel-bulk"
    trials = rows(folder / "runs.csv")
    require(len(trials) == 20 and all(int(t["samples"]) == 3539 for t in trials), folder)
    for turn in range(1, 11):
        pair = []
        for build in ["base", "opt"]:
            values = rows(folder / f"photo-4-640-{build}-pin-full-{turn}.csv")
            require(len(values) == 3539, folder)
            pair.append([(r["sha256"], r["checksum"]) for r in values])
        require(pair[0] == pair[1], turn)
    save("image-bulk", trials)


def paired_video():
    offline = read(root / "offline/cameras.json")
    require(len(offline) == 6, "offline")
    reference = None
    for camera in offline:
        folder = root / "offline" / camera["run"]
        boxes = (folder / "boxes-0.csv").read_bytes()
        pts = [(r["sequence"], r["pts"]) for r in rows(folder / "frames-0.csv") if r["event"] == "Frame"]
        require(camera["output"] == len(pts) == 180 and not camera["CurrentOwnedBytes"], folder)
        require(reference is None or reference == (boxes, pts), folder)
        reference = boxes, pts
    save("offline", offline)
    data = []
    for folder in sorted((root / "rtsp-mix").glob("*/*/summary.json")):
        camera, = list(camera_results(folder))
        require(camera["sent_matches"] == camera["output"] and not camera["CurrentOwnedBytes"]
                and not camera["error"], folder)
        data.append(dict(policy=folder.parents[1].name.split("-")[0], turn=folder.parents[1].name[-1],
                         **{k: v for k, v in camera.items() if k not in ("source", "gc")}))
    require(len(data) == 6, "rtsp-mix")
    save("mixed-cores", data)
    final_rows = [c for path in sorted((root / "linux/sync-final").glob("*/summary.json"))
                  for c in read_trial(path.parent)]
    require(len(final_rows) == 57, "sync-final")
    for c in final_rows:
        c["suite"] = "final-synchronous"
    save("sync-final", list(capacity_points(final_rows)))


def quality():
    data = []
    for label, path, base in [
        ("Intel", "win-complete/managed-c6-w4-r0", "win-check/adapter-c4-w4-r0"),
        ("SSE2 JIT", "sse-complete/managed-c6-w4-r0", "win-check/adapter-c4-w4-r0"),
        ("AMD", "linux/amd-main/full-r0", "accept-full"),
        ("QDQ", "qdq-eval-all/ort-c6-w4-r0", "accept-full"),
        ("QDQ FP32 head", "qdq-head-eval-all/ort-c6-w4-r0", "accept-full")]:
        source = root / path
        baseline = Path("artifacts") / base
        delta = box_changes(baseline, source, 5000)
        stats = read(source / "accuracy.json")
        if not delta:
            require(stats == read(baseline / "accuracy.json"), path)
        require(stats["images"] == 5000, path)
        data.append(dict(name=label, changed_images=delta, reference=base, **stats))
    for i, label in enumerate(["Intel", "QDQ", "QDQ FP32 head"]):
        stats = read(root / "holdout" / str(i) / "accuracy.json")
        require(stats["images"] == 4900, label)
        data.append(dict(name=label, **stats))
    save("quality", data)

def detection():
    data = []
    for host, folder in [("win", root / "win-main"), ("amd", root / "linux/amd-main")]:
        for tag in ["jpeg-managed", "jpeg-ort"] + (["raw", "quant-managed", "quant-ort", "quant-qdq", "quant-qdq-head"] if host == "win" else []):
            for turn in range(3):
                trial = folder / f"{tag}-r{turn}"
                summary = read(trial / "summary.json")
                samples = rows(trial / "samples.csv")
                n = 1000 if tag.startswith("jpeg") else 100
                names = Path(f"artifacts/coco/test{turn}.txt").read_text().splitlines()[:n]
                require([r["file"] for r in samples] == names and len(set(names)) == summary["samples"] == n, trial)
                times = [float(r["infer_ms" if tag == "raw" else "ms"]) for r in samples]
                extra = {}
                if tag == "raw":
                    reference = Path("artifacts/reference-final")
                    peak = np.zeros(2)
                    crossings = 0
                    for name in names[:5]:
                        file = name + ".output"
                        require((trial / file).read_bytes() == (reference / f"accept-{turn}" / file).read_bytes(), file)
                        a, b = [np.fromfile(f / file, np.float32).reshape(84, 8400)
                                for f in (trial, reference / f"ort-accept-{turn}")]
                        require(np.isfinite(a).all() and np.isfinite(b).all(), file)
                        diff = np.abs(a - b)
                        peak = np.maximum(peak, [diff[:4].max(), diff[4:].max()])
                        crossings += np.count_nonzero((a[4:].max(axis=0) >= .25) != (b[4:].max(axis=0) >= .25))
                    extra.update(run_fps=n * 1000 / sum(times), max_xywh=peak[0], max_score=peak[1], crossings=crossings)
                else:
                    for stage in ("decode_ms", "pre_ms", "infer_ms", "post_ms"):
                        extra[stage] = median(float(r[stage]) for r in samples)
                    if tag.startswith("jpeg"):
                        base = Path("artifacts") / (host + "-release") / f"{tag[5:]}-c4-w1-r{turn}"
                        extra["changed_images"] = box_changes(base, trial, n)
                p50, p95, p99 = np.percentile(times, [50, 95, 99])
                data.append(dict(host=host, test=tag, turn=turn, images=n, fps=summary["fps"],
                                 p50=p50, p95=p95, p99=p99, load_ms=summary["loadMs"],
                                 first_ms=summary.get("firstMs"), cpu_ms=summary["cpuMs"]/n,
                                 peak_mib=summary["peakBytes"]/2**20, **extra))
    save("detection", data)


def service():
    data = []
    for host, folder in [("win", root / "win-main"), ("amd", root / "linux/amd-main")]:
        for mode, levels in [("http", [1, 2, 4, 8, 16, 32]), ("mixed", [4, 16]), ("burst", [48, 64])]:
            for turn in range(3):
                trial = folder / mode / f"s4-r{turn}"
                for level in levels:
                    result = read(trial / f"c{level}.json")
                    samples = rows(trial / f"c{level}.csv")
                    n = result["images"]
                    status = Counter(row["status"] for row in samples[:n])
                    require(status == result["status"] and sum(status.values()) == n and
                            status["200"] == result["success"] and set(status) <= {"200", "429"}, trial)
                    for row in samples[:n]:
                        if row["status"] == "200":
                            require(isinstance(json.loads(row["body"])["boxes"], list), trial)
                    if mode == "mixed":
                        events = read(trial / f"video-{level}.json")
                        stats = events[-1]["statistics"]
                        require(events[-1]["kind"] == "complete" and stats["framesRead"] == stats["framesProcessed"] == 84
                                and not stats["currentOwnedBytes"] and not stats["currentOwnedFrames"], trial)
                    data.append(dict(host=host, mode=mode, rejected=status["429"],
                                     **{k: v for k, v in result.items() if k != "status"}))
    save("http", data)


if __name__ == "__main__":
    ab()
    video()
    paired_video()
    bulk_image()
    quality()
    detection()
    service()
