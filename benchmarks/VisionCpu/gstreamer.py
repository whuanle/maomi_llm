"""Compare file to delivered RGB on Linux using one decoder thread and four cores."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter, process_time

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst


def gstreamer(rgb):
    output = "videoconvert n-threads=1 ! video/x-raw,format=RGB ! " if rgb else ""
    pipeline = Gst.parse_launch(
        "filesrc name=input ! qtdemux ! avdec_h264 max-threads=1 ! "
        + output + "fakesink name=sink sync=false signal-handoffs=true")
    pipeline.get_by_name("input").set_property("location", str(args.clip.resolve()))
    records = []

    def on_buffer(sink, buffer, pad):
        records.append((int(buffer.pts), buffer.get_size()))

    pipeline.get_by_name("sink").connect("handoff", on_buffer)
    bus = pipeline.get_bus()
    cpu = process_time()
    start = perf_counter()
    try:
        pipeline.set_state(Gst.State.PLAYING)
        message = bus.timed_pop_filtered(60 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
        if message is None:
            raise TimeoutError("GStreamer pipeline timed out")
        if message.type == Gst.MessageType.ERROR:
            raise RuntimeError(message.parse_error())
    finally:
        pipeline.set_state(Gst.State.NULL)
    seconds, cpu_seconds = perf_counter() - start, process_time() - cpu
    if len(records) != 180 or any(a[0] >= b[0] for a, b in zip(records, records[1:])):
        raise ValueError("Frame count or display order differs")
    if rgb and any(size != 1920 * 1080 * 3 for _, size in records):
        raise ValueError("Invalid RGB extent")
    (folder / "frames.json").write_text(json.dumps(records))
    return seconds, cpu_seconds, len(records)


def maomi():
    command = [args.dotnet, args.runner, "--model", args.model, "--threads", "4",
               "--mask", "f", "--decoder-threads", "1", "--streams", "1", "--fps", "0",
               "--mode", "rgb", "--input", args.clip, "--output", folder]
    env = dict(os.environ, DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0")
    subprocess.run(command, check=True, env=env, timeout=60)
    result = json.loads((folder / "summary.json").read_bytes())
    camera = result["Cameras"][0]
    # RGB-only mode bypasses the detection queue and its ownership statistics.
    phases = camera["Phases"]
    if (camera["Output"] != 180 or camera["Error"] or phases["Decoded"] != 180
            or phases["Converted"] != 180 or camera["Geometry"]["PixelExtentBytes"] != 1920 * 1080 * 3):
        raise ValueError(camera)
    return result["Seconds"], result["CpuMs"] / 1000, camera["Output"]


parser = argparse.ArgumentParser()
parser.add_argument("dotnet", type=Path)
parser.add_argument("runner", type=Path)
parser.add_argument("model", type=Path)
parser.add_argument("clip", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
os.sched_setaffinity(0, [0, 1, 2, 3])
Gst.init(None)
args.output.mkdir(parents=True, exist_ok=False)
stages = ["gst-decode", "gst-rgb", "maomi-rgb"]
digest = hashlib.sha256(args.clip.read_bytes()).hexdigest()
with (args.output / "gstreamer.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["engine", "turn", "frames", "seconds", "cpu_seconds", "fps", "gst", "sha256"])
    for turn in range(3):
        for stage in stages[turn:] + stages[:turn]:
            folder = args.output / f"{stage}-{turn}"
            folder.mkdir()
            elapsed, cpu, count = maomi() if stage == "maomi-rgb" else gstreamer(stage == "gst-rgb")
            writer.writerow([stage, turn, count, elapsed, cpu, count / elapsed, Gst.version_string(), digest])
            file.flush()
            print(stage, turn, count / elapsed, flush=True)
