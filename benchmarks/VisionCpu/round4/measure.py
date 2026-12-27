"""Rotate three YOLOv8n builds over the frozen CommunityCpu JPEG lists."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_boxes import array, pairs


def run(opts, turn, build, env):
    dest = opts.out / f"{turn}-{build}"
    dest.mkdir()
    args = ["dotnet", opts.old if build == "old" else opts.new, opts.data / "yolov8n",
            opts.data / "coco", f"test{turn}.txt", dest, "ort" if build == "ort" else "managed",
            "4", "1", "100", "0.25", "0.45", "skia"]
    subprocess.run(args, env=env, check=True)
    info = json.loads((dest / "summary.json").read_bytes())
    rows = list(map(json.loads, (dest / "boxes.jsonl").read_bytes().splitlines()))
    times = sorted(r["Ms"] for r in rows)
    if len(rows) != 100 or info["samples"] != 100 or info["visibleCpus"] != 4:
        raise ValueError(dest)
    phases = {k.lower(): round(median(r[k] for r in rows), 5)
              for k in ("Decode", "Pre", "Infer", "Post")}
    return dict(turn=turn, build=build, fps=round(info["fps"], 4), p50=times[49], p95=times[94],
                cpu_ms=info["cpuMs"] / 100, peak_mib=round(info["peakBytes"] / 2**20, 2),
                controlled=info["controlledPeak"], **phases), rows


def check_boxes(rows):
    matched = 0
    min_iou = 1.
    max_score = max_coord = 0.
    for old, new, ort in zip(rows["old"], rows["new"], rows["ort"], strict=True):
        if not old["File"] == new["File"] == ort["File"] or old["Boxes"] != new["Boxes"]:
            raise ValueError(f"Managed box or image order mismatch at {new['File']}")
        a, b = array(new["Boxes"]), array(ort["Boxes"])
        matches, removed, added = pairs(a, b)
        if removed or added:
            raise ValueError(f"Unmatched ORT boxes at {new['File']}: {removed}, {added}")
        for left, right, iou in matches:
            diff = abs(a[left] - b[right])
            matched += 1
            min_iou = min(min_iou, iou)
            max_score = max(max_score, diff[1])
            max_coord = max(max_coord, max(diff[2:]))
    return dict(matched=matched, min_iou=round(min_iou, 9),
                max_score=round(max_score, 9), max_coord=round(max_coord, 9))


def check_outputs(opts, turn, files, env):
    # Re-run the first five JPEGs outside timing. Compare all scores and coordinates.
    for build, runner in (("old", opts.old), ("new", opts.new)):
        dest = opts.out / f"raw-{turn}-{build}"
        subprocess.run(["dotnet", runner, opts.data / "yolov8n", opts.data / "coco",
                        f"test{turn}.txt", dest, "managed", "4", "1", "5", "0.25", "0.45",
                        "skia", "5"], env=env, check=True, stdout=subprocess.DEVNULL)
    for file in files:
        old = (opts.out / f"raw-{turn}-old" / (file + ".output")).read_bytes()
        new = (opts.out / f"raw-{turn}-new" / (file + ".output")).read_bytes()
        if len(old) != 84 * 8400 * 4 or old != new:
            raise ValueError(f"FP32 mismatch at {file}")


def main(opts):
    opts.out.mkdir(parents=True)
    env = dict(os.environ, DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0",
               DOTNET_ReadyToRun="1")
    lock = opts.lab / "formal.lock"
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            time.sleep(.2)
    jobs = []
    try:
        psutil.Process().cpu_affinity([0, 2, 4, 6])
        order = ["old", "new", "ort"]
        for turn in range(3):
            metrics, rows = {}, {}
            for build in order:
                metrics[build], rows[build] = run(opts, turn, build, env)
            jobs.append((metrics, rows))
            order = order[1:] + order[:1]
    finally:
        lock.rmdir()
    psutil.Process().cpu_affinity([16, 17, 18, 19])
    with (opts.out / "metrics.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=jobs[0][0]["old"].keys())
        writer.writeheader()
        for turn, (metrics, rows) in enumerate(jobs):
            writer.writerows(metrics.values())
            files = [r["File"] for r in rows["new"][:5]]
            check_outputs(opts, turn, files, env)
            checks = dict(turn=turn, raw_exact=len(files), **check_boxes(rows))
            print(checks)
            (opts.out / f"verify-{turn}.json").write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--lab", type=Path, default=Path("G:/community-cpu-1227"))
    parser.add_argument("--data", type=Path, default=Path("G:/maomi-vision/artifacts"))
    parser.add_argument("--old", type=Path)
    parser.add_argument("--new", type=Path, default=Path("artifacts/vis/Maomi.LLM.VisionCpu.dll"))
    opts = parser.parse_args()
    opts.old = opts.old or opts.lab / "p2/win-vision/Maomi.LLM.VisionCpu.dll"
    main(opts)
