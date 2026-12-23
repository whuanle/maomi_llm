"""Evaluate direct 1080p 4:2:0 preprocessing with the same Maomi C# YOLO session."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "VisionVideo"))
from quality import score
from yuv import convert, plane_view, reference


def detect(process, tensor):
    process.stdin.write(memoryview(tensor).cast("B"))
    process.stdin.flush()
    return json.loads(process.stdout.readline())


def run(process, clip, output):
    tensors = [np.empty((3, 640, 640), np.float32) for _ in range(3)]
    prediction = {"rgb": [], "direct": []}
    with av.open(str(clip)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        for seq, frame in enumerate(container.decode(stream), 1):
            if (frame.width, frame.height) != (1920, 1080) or frame.format.name not in ("yuv420p", "yuvj420p"):
                raise ValueError(clip)
            if frame.colorspace not in (1, 5, 6) or frame.color_range not in (1, 2):
                raise ValueError("Expected BT.601/709 and explicit range")
            matrix = "709" if frame.colorspace == 1 else "601"
            full = frame.color_range == 2
            y, u, v = map(plane_view, frame.planes)
            reference(frame, tensors[0], src_colorspace="ITU" + matrix, src_color_range=frame.color_range, threads=1)
            convert(y, u, v, matrix, full, tensors[1])
            uv = np.stack((u, v), axis=-1)
            convert(y, uv[:, :, 0], uv[:, :, 1], matrix, full, tensors[2])
            if not np.array_equal(tensors[1], tensors[2]):
                raise ValueError((clip, seq, "NV12 layout"))
            for index, mode in enumerate(prediction):
                prediction[mode].append((seq, detect(process, tensors[index])))
    labels = clip.with_name(clip.name.split("-1080p")[0] + ".gt.txt")
    digest = hashlib.sha256(clip.read_bytes()).hexdigest()
    for mode, records in prediction.items():
        folder = output / clip.stem / mode
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "frames-0.csv").open("w", newline="") as frames, \
                (folder / "boxes-0.csv").open("w", newline="") as boxes:
            events, objects = csv.writer(frames), csv.writer(boxes)
            events.writerow(["event", "sequence", "boxes"])
            objects.writerow(["sequence", "class", "confidence", "x", "y", "width", "height"])
            for seq, items in records:
                events.writerow(["Frame", seq, len(items)])
                for item in items:
                    objects.writerow([seq, item["ClassId"], item["Confidence"], item["X"], item["Y"],
                                      item["Width"], item["Height"]])
        result = score(folder, labels)
        (folder / "metrics.json").write_text(json.dumps(result["frames"]))
        yield dict(clip=clip.name, sha256=digest, mode=mode, frames=len(records), **result["totals"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runner", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/yuv-detection"))
    args = parser.parse_args()
    command = ["dotnet", str(args.runner), "--video-tensors", "artifacts/yolov8n"]
    rows = []
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:
            for scene in ["04", "11"]:
                source = Path(f"artifacts/video/clips/MOT17-{scene}-SDP-1080p.mp4")
                rows.extend(run(process, source, args.output))
        finally:
            process.stdin.close()
        if process.wait(timeout=30):
            raise RuntimeError("C# detection failed")
    with (args.output / "yuv-detection.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
