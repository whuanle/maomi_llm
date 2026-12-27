"""Replay the frozen CommunityCpu jobs on both builds under a common CPU lease."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time

import psutil


def read_rows(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def verify_raw(turn):
    source = opts.lab / "raw" / f"accept-{turn}"
    command = json.loads((source / "command.json").read_bytes())["args"]
    dest = opts.out.resolve() / f"raw-{turn}"
    command[1] = str(opts.vision.resolve())
    command[5] = str(dest)
    command[9] = "5"
    env = dict(os.environ, DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0", DOTNET_ReadyToRun="1")
    subprocess.run(command, cwd=opts.tensor_root, env=env, check=True)
    outputs = sorted(dest.glob("*.output"))
    if len(outputs) != 5 or any(path.read_bytes() != (source / path.name).read_bytes() for path in outputs):
        raise ValueError(f"Prediction mismatch in {dest}")
    print(f"{dest.name}: 5 matching FP32 tensors", flush=True)


def check(mode, reference, trial, dump):
    if mode == "yolo":
        rows = read_rows(trial / "boxes.jsonl")
        expected = read_rows(reference / "boxes.jsonl")
        if [(r["File"], r["Boxes"]) for r in rows] != [(r["File"], r["Boxes"]) for r in expected]:
            raise ValueError(f"Box mismatch in {trial}")
        return [r["Ms"] for r in rows], sum(len(r["Boxes"]) for r in rows)
    rows = read_rows(trial / "rows.jsonl")
    if [r["id"] for r in rows] != [r["id"] for r in read_rows(reference / "rows.jsonl")]:
        raise ValueError(f"Page order mismatch in {trial}")
    if dump:
        for i in range(len(rows)):
            file = f"output/{i:06d}.bin"
            data = (trial / file).read_bytes()
            if len(data) != 640 * 640 * 4 or data != (reference / file).read_bytes():
                raise ValueError(f"Probability mismatch in {trial / file}")
    return [r["ms"] for r in rows], 640 * 640 * len(rows) if dump else 0


def run(mode, tiered, ready, turn, build):
    source = opts.lab / mode / f"{'managed' if mode == 'yolo' else 'stock'}-{turn}"
    command = json.loads((source / "command.json").read_bytes())["args"]
    dest = opts.out / f"{mode}-{tiered}{ready}-{turn}-{build}"
    dest.mkdir(parents=True)
    if build == "new":
        command[1] = str(opts.vision if mode == "yolo" else opts.ocr)
    command[5] = str(dest)
    dump = turn == 3
    env = dict(os.environ, DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation=str(tiered),
               DOTNET_ReadyToRun=str(ready), OCR_DUMP=str(int(dump)), OCR_MIN_WORKERS="1", OCR_DET_PERMITS="4")
    with (dest / "run.log").open("wb") as log:
        subprocess.run(command, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    info = json.loads((dest / "summary.json").read_bytes())
    if mode == "det" and (info["permits"], info["workers"]) != (4, 4):
        raise ValueError(dest)
    times, compared = check(mode, source, dest, dump)
    if len(times) != 100 or info.get("remaining", 0) != 0:
        raise ValueError(dest)
    times.sort()
    record = dict(mode=mode, tier=tiered, r2r=ready, turn=turn, build=build,
                  rate=round(100 / info["seconds"], 3), p50=times[49], p95=times[94],
                  cpu_ms=info["cpuMs"] / 100, peak_mib=round((info.get("peakBytes") or info["peak"]) / 2**20, 2),
                  controlled=info.get("controlledPeak") or info["controlled"], compared=compared)
    print(dest.name, record["rate"], record["p95"], record["peak_mib"], record["controlled"], flush=True)
    return record


def measure():
    psutil.Process().cpu_affinity([0, 2, 4, 6])
    with (opts.out / "metrics.csv").open("x", newline="") as output:
        writer = None
        for turn in range(opts.rounds):
            for job in opts.jobs:
                mode, flags = job.split("-")
                for build in (["old", "new"] if turn % 2 == 0 else ["new", "old"]):
                    record = run(mode, int(flags[0]), int(flags[1]), turn, build)
                    if writer is None:
                        writer = csv.DictWriter(output, fieldnames=record.keys())
                        writer.writeheader()
                    writer.writerow(record)
                    output.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("jobs", nargs="+", choices=["det-11", "det-10", "det-01", "det-00", "yolo-01", "yolo-11"])
    parser.add_argument("--lab", type=Path, default=Path("G:/community-cpu-1227"))
    parser.add_argument("--ocr", type=Path, default=Path("artifacts/ocr/Runner.dll"))
    parser.add_argument("--vision", type=Path, default=Path("artifacts/vis/Maomi.LLM.VisionCpu.dll"))
    parser.add_argument("--tensor-root", type=Path, default=Path("G:/maomi-vision"))
    parser.add_argument("--rounds", type=int, default=3, choices=[1, 2, 3])
    opts = parser.parse_args()
    opts.out.mkdir(parents=True)
    lock = opts.lab / "formal.lock"
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            time.sleep(.2)
    try:
        measure()
    finally:
        lock.rmdir()
    psutil.Process().cpu_affinity([12, 13, 14, 15])
    if any(job.startswith("yolo-") for job in opts.jobs):
        for turn in range(opts.rounds):
            verify_raw(turn)
    for job in opts.jobs:
        mode, flags = job.split("-")
        if mode == "det":
            run(mode, int(flags[0]), int(flags[1]), 3, "new")
