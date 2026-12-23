"""Compare CPU placement, keeping the 1080p30 stream and inference budget explicit."""
import argparse
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import run
from capacity import aggregate
from evidence import capacity_points, write_table
from sustained import read_trial
from summarize import percentile, read_csv


def settings(platform, extra=False):
    if not extra:
        yield "one", "1", 1, (1, 2, 3)
    if platform == "amd":
        yield "eight", "ff", 8, (13, 14, 15) if extra else (8, 12, 16)
        yield "all", "ffff", 8, (13, 14, 15) if extra else (8, 12, 16)
    else:
        if not extra:
            yield "eight", "3555", 4, (1, 2, 4)
        yield "all", "fffff", 4, (5, 6, 7, 8, 9, 10) if extra else (1, 2, 4)


def long_run(config):
    run.ROOT = config.root
    linux = config.platform == "amd"
    count = 8 if linux else 4
    path = config.root / ("soak-multi-" + config.platform) / f"four-1080p-{count}x5-r1"
    params = SimpleNamespace(
        model=str(config.model.resolve()), live=True, mask="f" if linux else "55", threads=4,
        decoder_threads=1, queue=4, age_ms=750, consumer_ms=0, width=1920,
        max_height=1080, boxes=False, frames=0, annex_b=linux, scenes="03",
        disconnect=0, jitter_ms=0, pause_every=0, pause_ms=0, input_fps=30,
        server_cpus="4,5" if linux else "16,17,18,19", seconds=600)
    if run.run_case(params, config.build, path, count, 5, 1080, "detect"):
        raise RuntimeError(path)


def measure(config, extra):
    run.ROOT = config.root
    linux = config.platform == "amd"
    for name, mask, threads, counts in settings(config.platform, extra):
        params = SimpleNamespace(
            model=str(config.model.resolve()), live=True, mask=mask, threads=threads,
            decoder_threads=1, queue=4, age_ms=750, consumer_ms=0, width=1920,
            max_height=1080, boxes=False, frames=0, annex_b=linux, scenes="03",
            disconnect=0, jitter_ms=0, pause_every=0, pause_ms=0, input_fps=30,
            server_cpus="14,15" if linux else "16,17,18,19", seconds=6)
        for turn in range(3):
            # The second batch filled gaps in the initial sweep in ascending order.
            order = counts if extra else counts[turn:] + counts[:turn]
            for count in order:
                path = config.root / ("sweep-" + config.platform) / f"{name}-1080p-{count}x5-r{turn + 1}"
                if (path / "summary.json").exists():
                    continue
                if run.run_case(params, config.build, path, count, 5, 1080, "detect"):
                    raise RuntimeError(path)


def by_minute(trial, cameras):
    """Group by result arrival time. A late frame counts in the minute it was delivered."""
    sent = {(r["channel"], r["epoch"], r["rtp_timestamp"]): int(r["sent_monotonic_ns"])
            for r in read_csv(trial / "sent.csv")}
    minutes = [[[] for _ in cameras] for _ in range(10)]
    for camera in cameras:
        index = camera["camera"]
        previous = 0
        for row in read_csv(trial / f"frames-{index}.csv"):
            if row["event"] != "Frame":
                continue
            sequence = int(row["sequence"])
            if sequence <= previous or int(row["pts"]) != (sequence - 1) * 3000:
                raise ValueError((trial, index, sequence))
            previous = sequence
            key = (str(index), row["epoch"], row["pts"])
            latency = (int(row["monotonic_ns"]) - sent[key]) / 1e6
            if latency < 0:
                raise ValueError((trial, key, latency))
            minute = int(float(row["seconds"]) // 60)
            if minute < 10:
                minutes[minute][index].append(latency)
    memory = read_csv(trial / "memory.csv")
    for minute, streams in enumerate(minutes):
        samples = [row for row in memory if minute <= float(row["seconds"]) / 60 < minute + 1]
        first, last = samples[0], samples[-1]
        cpu_seconds = (float(last["cpu_ms"]) - float(first["cpu_ms"])) / 1000
        yield dict(suite=cameras[0]["suite"], minute=minute + 1,
                   outputs=sum(map(len, streams)), min_fps=min(map(len, streams)) / 60,
                   worst_p95_ms=max(percentile(ages, 95) for ages in streams),
                   median_rss_mib=median(int(row["working_set"]) for row in samples) / 2**20,
                   cpu_cores=cpu_seconds / (float(last["seconds"]) - float(first["seconds"])))


def export_long_runs(root, destination):
    rows, runs, minutes = [], [], []
    for platform, count in [("win", 4), ("amd", 8)]:
        folder = root / ("soak-multi-" + platform)
        trial = folder / f"four-1080p-{count}x5-r1"
        cameras = list(read_trial(trial))
        if len(cameras) != count or any(camera["seconds"] < 599 for camera in cameras):
            raise ValueError(trial)
        for camera in cameras:
            camera["suite"] = folder.name
            if camera["sent_matches"] != camera["output"] or camera["error"] or \
                    camera["CurrentOwnedFrames"] or camera["CurrentOwnedBytes"]:
                raise ValueError((trial, camera["camera"]))
        result, = aggregate(folder, cameras)
        result["suite"] = folder.name
        result["min_selected_coverage"] = min(camera["selected_coverage"] for camera in cameras)
        result["min_input"] = min(camera["input_fps"] for camera in cameras)
        result["outputs"] = sum(camera["output"] for camera in cameras)
        result["selected"] = sum(camera["FramesSelected"] for camera in cameras)
        result["stop_boundary"] = (result["selected"] - result["outputs"] - result["queue"]
                                   - result["expired"] - result["reconnect"])
        minutes.extend(by_minute(trial, cameras))
        rows.extend(cameras)
        runs.append(result)
    write_table(destination / "multi-soak-cameras.csv", rows)
    write_table(destination / "multi-soak-runs.csv", runs)
    write_table(destination / "multi-soak-minutes.csv", minutes)


def export(root, destination):
    rows = []
    for platform in ("amd", "win"):
        folder = root / ("sweep-" + platform)
        for summary in sorted(folder.glob("*/summary.json")):
            metadata = json.loads(summary.read_bytes())
            cameras = list(read_trial(summary.parent))
            if len(cameras) != int(metadata["Parameters"]["--streams"]):
                raise ValueError(summary)
            for camera in cameras:
                camera["suite"] = folder.name
                rows.append(camera)
    points = list(capacity_points(rows))
    expected = {(f"sweep-{platform}", f"{name}-1080p-{count}x5")
                for platform in ("win", "amd")
                for extra in (False, True) for name, _, _, counts in settings(platform, extra)
                for count in counts}
    actual = {(row["suite"], row["point"]) for row in points}
    if actual != expected or any(row["rounds"] != 3 for row in points):
        raise ValueError("Expected three rounds at each setting on both platforms")
    write_table(destination / "cpu-sweep-cameras.csv", rows)
    write_table(destination / "cpu-sweep-points.csv", points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", choices=["amd", "win"])
    parser.add_argument("--root", type=Path, default=Path("artifacts/video"))
    parser.add_argument("--build", default="final")
    parser.add_argument("--model", type=Path, default=Path("artifacts/yolov8n"))
    parser.add_argument("--export", type=Path)
    parser.add_argument("--soak", action="store_true")
    args = parser.parse_args()
    if args.export:
        if args.soak:
            export_long_runs(args.root, args.export)
        else:
            export(args.root, args.export)
    elif args.platform:
        if args.soak:
            long_run(args)
        else:
            measure(args, extra=False)
            measure(args, extra=True)
    else:
        parser.error("Specify --platform or --export")
