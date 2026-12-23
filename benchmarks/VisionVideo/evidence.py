"""Export the per-camera evidence from completed trials without machine-local paths."""
import argparse
import csv
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import median

from capacity import aggregate
from quality import compare
from summarize import camera_results, read_csv
from timeline import timeline


def write_table(path, records):
    records = list(records)
    if not records:
        return
    columns = list(dict.fromkeys(key for record in records for key in record))
    with path.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def capacity_points(cameras):
    """Screen every camera in each repeated live trial, including startup losses."""
    groups = defaultdict(list)
    for row in cameras:
        if row["input_fps"] is None or row["seconds"] > 590 or "FramesSelected" not in row:
            continue
        name, _, round_id = row["run"].rpartition("-r")
        if round_id.isdecimal():
            groups[row["suite"], name].append(row)
    for (suite, name), rows in sorted(groups.items()):
        trials = defaultdict(list)
        for row in rows:
            trials[row["run"]].append(row)
        target = float(rows[0]["target"])
        streams = len(next(iter(trials.values())))
        worst_rate = min(row["after_first_second_fps"] or 0 for row in rows)
        worst_coverage = min(row["selected_coverage"] or 0 for row in rows)
        worst_input = min(row["input_fps"] for row in rows)
        worst_tail = max(row["sent_to_output_ms_p95"] or 0 for row in rows)
        complete = all(row["output"] == row["sent_matches"] and row["output"] > 0
                       and not row["error"] and row["CurrentOwnedBytes"] == 0
                       and row["CurrentOwnedFrames"] == 0 for row in rows)
        passed = (len(trials) >= 3 and complete and worst_rate >= .95 * target
                  and worst_coverage >= .95 and worst_input >= 28.5 and worst_tail <= 750)
        yield dict(suite=suite, point=name, rounds=len(trials), height=rows[0]["EncodedHeight"],
                   streams=streams, target=target, min_input=worst_input,
                   median_total=median(sum(row["output_fps"] for row in trial) for trial in trials.values()),
                   min_steady=worst_rate, min_full_coverage=min(row["coverage"] or 0 for row in rows),
                   min_selected_coverage=worst_coverage, max_p95_ms=worst_tail,
                   queue_drops=sum(row["FramesDroppedByQueue"] for row in rows),
                   age_drops=sum(row["FramesDroppedByAge"] for row in rows),
                   reconnect_drops=sum(row["FramesDroppedByReconnect"] for row in rows),
                   passed=passed)


def test_runs(root):
    for platform, log in (("win-x64", "windows-review.log"), ("linux-x64", "linux-logs/final.log")):
        if not (root / log).exists():
            continue
        for line in (root / log).read_text(encoding="utf-8-sig").splitlines():
            match = re.search(r"\btest-(?:review|final)-(jit|aot)-([a-z-]+) (\d+)$", line)
            if match:
                kind, name, status = match.groups()
                yield dict(platform=platform, runtime=kind, test="--" + name, exit_code=int(status))


def compact(root, output, suites):
    builds = {}
    cameras = []
    capacities = []
    quality = []
    for suite in suites:
        folder = root / suite
        live_rows = []
        reports = sorted(folder.rglob("summary.json"))
        if not reports:
            raise FileNotFoundError(f"No completed trials in {folder}")
        for report in reports:
            run = report.parent
            meta = json.loads(report.read_text())
            args = meta["Parameters"]
            source = args["--input"]
            live = source.startswith("rtsp://")
            if live:
                sent = read_csv(run / "sent.csv")
                sources = {int(row["channel"]): row["source"] for row in sent}
            else:
                source = Path(source.replace("\\", "/")).name
            build = run / "build.json"
            key = run.name.split("-")[0] if build.exists() else run.name
            if suite == "amd-30":
                key = "linux-jit"
            if suite == "amd-matrix":
                key = "linux-jit-matrix"
            if build.exists():
                signature = json.loads(build.read_text())
                if key in builds and builds[key] != signature:
                    raise ValueError(f"Changed binary for {key} in {suite}")
                builds[key] = signature
            for camera in camera_results(report):
                if camera["error"]:
                    raise ValueError(f"Include failed trials in a separate incident log: {run}")
                camera.update(source=sources[camera["camera"]] if live else source, mask=args.get("--mask", ""),
                              os=meta["OS"], decoder_threads=args.get("--decoder-threads", "1"),
                              mode=args.get("--mode", "detect"), age_limit_ms=args.get("--age-ms", "750"),
                              consumer_delay_ms=args.get("--consumer-ms", "0"),
                              queue_capacity=args.get("--queue", "1"), target=args["--fps"],
                              threads=args["--threads"], jit=meta["Jit"], runtime=meta["Runtime"],
                              load_ms=meta["LoadMs"], native_ms=meta["NativeMs"], warmup_ms=meta["FirstWarmupMs"])
                geometry = meta["Cameras"][camera["camera"]]["Geometry"]
                for field in ("EncodedWidth", "EncodedHeight", "DecodedWidth", "DecodedHeight"):
                    camera[field] = geometry[field]
                frames = read_csv(run / f"frames-{camera['camera']}.csv")
                camera["boxes"] = sum(int(row["boxes"] or 0) for row in frames)
                cameras.append(dict(suite=suite, build=key, **camera))
                if live and "FramesSelected" in camera and (run / "command.json").exists():
                    live_rows.append(camera)
            if meta["Seconds"] >= 590 and live and len(meta["Cameras"]) == 1 and args.get("--mode", "detect") == "detect":
                timeline(run)
                for name in ("memory.csv", "timeline.csv", "missing.csv"):
                    if (run / name).exists():
                        with (run / name).open(encoding="utf8") as file:
                            (output / f"{suite}-{name}").write_text(file.read(), encoding="utf8", newline="\n")
        if live_rows:
            capacities.extend(dict(suite=suite, **row) for row in aggregate(folder, live_rows))
        if (folder / "quality.json").is_file():
            for row in json.loads((folder / "quality.json").read_text()):
                source = Path(row["run"].replace("\\", "/")).parent.name
                quality.append(dict(suite=suite, source=source, frames=len(row["frames"]), **row["totals"]))
    write_table(output / "cameras.csv", cameras)
    write_table(output / "capacity.csv", capacities)
    write_table(output / "points.csv", capacity_points(cameras))
    write_table(output / "quality.csv", quality)
    if {"eval-baseline", "eval-sampled"}.issubset(suites):
        write_table(output / "parity.csv", compare(root / "eval-baseline", root / "eval-sampled"))
    write_table(output / "reference.csv", read_csv(root / "ref4/reference.csv"))
    write_table(output / "yuv.csv", read_csv(root / "yuv.csv"))
    if (root / "yuv-color.csv").exists():
        write_table(output / "yuv-color.csv", read_csv(root / "yuv-color.csv"))
    write_table(output / "tests.csv", test_runs(root))
    versions = json.loads((root / "ref4/versions.json").read_text())
    for field in ("model", "file", "output", "weights"):
        versions["parameters"][field] = Path(versions["parameters"][field].replace("\\", "/")).name
    for name, obj in (("builds", builds), ("versions", versions)):
        (output / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")
    for name in ("manifest.json", "order.json"):
        shutil.copyfile(root / name, output / name)
    print(len(cameras), "camera rows,", len(capacities), "live trials,", len(quality), "labelled evaluations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suites", nargs="+")
    parser.add_argument("--root", type=Path, default=Path("artifacts/video"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    config = parser.parse_args()
    config.output.mkdir(exist_ok=True, parents=True)
    compact(config.root, config.output, config.suites)
