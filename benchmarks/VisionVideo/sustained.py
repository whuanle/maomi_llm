"""Bracket the 5 FPS live capacity with adjacent three-run tests on Linux."""
import argparse
from collections import defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
from types import SimpleNamespace

import run
from capacity import aggregate
from evidence import capacity_points, write_table
from summarize import camera_results, percentile, read_csv

SEEDS = {720: 10, 1080: 9, 1440: 7, 2160: 5}
SUITE = "amd-sustained"
ROUNDS = 3


def read_trial(path):
    report = json.loads((path / "summary.json").read_text())
    params = report["Parameters"]
    names = {int(row["channel"]): row["source"] for row in read_csv(path / "sent.csv")}
    for row in camera_results(path / "summary.json"):
        camera = report["Cameras"][row["camera"]]
        row.update(suite=SUITE, source=names[row["camera"]], target=int(params["--fps"]),
                   EncodedHeight=camera["Geometry"]["EncodedHeight"],
                   DecodedHeight=camera["Geometry"]["DecodedHeight"],
                   queue_capacity=int(params["--queue"]), mask=params["--mask"],
                   threads=int(params["--threads"]), model_sha256=report["ModelSha256"])
        yield row


def evaluate(config, height, streams):
    options = SimpleNamespace(
        model=str(config.model.resolve()), live=True, mask="f", threads=4,
        decoder_threads=1, queue=4, age_ms=750, consumer_ms=0, width=1920,
        max_height=1080, boxes=False, frames=0, annex_b=True, scenes="03",
        disconnect=0, jitter_ms=0, pause_every=0, pause_ms=0,
        input_fps=30, server_cpus=None, seconds=30)
    rows = []
    for number in range(1, ROUNDS + 1):
        path = config.root / SUITE / f"jit-detect-{height}p-{streams}x5-r{number}"
        if not (path / "summary.json").exists():
            status = run.run_case(options, config.build, path, streams, 5, height, "detect")
            if status:
                raise RuntimeError(f"Benchmark exited with status {status} at {path}")
        rows.extend(read_trial(path))
    point, = capacity_points(rows)
    print(datetime.now().isoformat(), json.dumps(point), flush=True)
    return point["passed"]


def measure(config):
    run.ROOT = config.root
    os.sched_setaffinity(0, {4, 5})
    history = defaultdict(dict)
    print("Start", datetime.now().isoformat(), flush=True)
    for _ in range(config.max_points):
        candidates = []
        for height, seed in SEEDS.items():
            observed = history[height]
            if len(set(observed.values())) == 2:
                continue
            # Cover each resolution before taking a further step along any one axis.
            if not observed:
                streams = seed
            elif any(observed.values()):
                streams = max(observed) + 1
            else:
                streams = min(observed) - 1
            if streams > 0:
                candidates.append((len(observed), height, streams))
        if not candidates:
            break
        _, height, streams = min(candidates)
        history[height][streams] = evaluate(config, height, streams)
    print("Finish", datetime.now().isoformat(), flush=True)


def extended_rows(trial):
    """Keep the full-trial decision but show whether high latency persists beyond startup."""
    sent = {(row["channel"], row["epoch"], row["rtp_timestamp"]): int(row["sent_monotonic_ns"])
            for row in read_csv(trial / "sent.csv")}
    for camera in read_trial(trial):
        channel = str(camera["camera"])
        frames = read_csv(trial / f"frames-{channel}.csv")
        late = [row for row in frames if row["event"] == "Frame" and float(row["seconds"]) >= 5]
        ages = [(int(row["monotonic_ns"]) - sent[channel, row["epoch"], row["pts"]]) / 1e6
                for row in late]
        camera["after_5s_fps"] = len(late) / (camera["seconds"] - 5)
        camera["after_5s_sent_to_output_ms_p95"] = percentile(ages, 95)
        yield camera


def export(root, output):
    output.mkdir(parents=True, exist_ok=True)
    folder = root / SUITE
    rows = []
    signatures = []
    for trial in sorted(folder.glob("*/summary.json")):
        rows.extend(extended_rows(trial.parent))
        signatures.append(json.loads((trial.parent / "build.json").read_text()))
    if not rows or any(signature != signatures[0] for signature in signatures):
        raise ValueError("Missing data or inconsistent binaries")
    points = list(capacity_points(rows))
    if any(point["rounds"] != ROUNDS for point in points):
        raise ValueError("Incomplete set of trials")
    for point in points:
        cameras = [row for row in rows if row["run"].rsplit("-r", 1)[0] == point["point"]]
        if len(cameras) != ROUNDS * point["streams"]:
            raise ValueError("Missing camera reports")
        point["after_5s_min_fps"] = min(row["after_5s_fps"] for row in cameras)
        point["after_5s_max_p95_ms"] = max(row["after_5s_sent_to_output_ms_p95"] for row in cameras)
    write_table(output / "sustained-cameras.csv", rows)
    write_table(output / "sustained-runs.csv", aggregate(folder, rows))
    write_table(output / "sustained-points.csv", points)
    (output / "sustained-build.json").write_text(json.dumps(signatures[0], indent=2) + "\n")
    print(len(rows), "camera records,", len(points), "three-round tests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("artifacts/video"))
    parser.add_argument("--build", default="bench-jit")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--max-points", type=int, default=10)
    parser.add_argument("--export", type=Path, help="Only export completed trials into this directory")
    args = parser.parse_args()
    if args.export:
        export(args.root, args.export)
    elif args.model:
        measure(args)
    else:
        parser.error("Specify --model to benchmark or --export to summarize")
