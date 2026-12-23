"""Verify weight provenance, per-image timing scope and FP32 raw tensors."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_tensor(path):
    tensor = np.fromfile(path, np.float32).reshape(84, 8400)
    if not np.isfinite(tensor).all():
        raise ValueError(path)
    return tensor


def timings(folder):
    with (folder / "samples.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    times = np.array([float(row["infer_ms"]) for row in rows])
    return [row["file"] for row in rows], times


parser = argparse.ArgumentParser()
parser.add_argument("export", type=Path, help="ONNX exported from the verified PyTorch checkpoint")
parser.add_argument("pt", type=Path)
parser.add_argument("--root", type=Path, default=Path("artifacts/reference"))
parser.add_argument("--managed", default="accept")
parser.add_argument("--ort", default="ort-accept")
args = parser.parse_args()
original = Path("artifacts/yolov8n/yolov8n.onnx")
model = onnx.load(original).graph
reference = onnx.load(args.export).graph
if list(model.node) != list(reference.node) or list(model.initializer) != list(reference.initializer):
    raise ValueError("The exported graph or its weights differ.")
if sha256(args.pt) != "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36":
    raise ValueError("Unexpected checkpoint")
info = dict(onnx=sha256(original), exported=sha256(args.export), pt=sha256(args.pt),
            nodes=len(model.node), initializers=len(model.initializer))
(args.root / "model.json").write_text(json.dumps(info, indent=2))
print(info)
with (args.root / f"raw-{args.managed}.csv").open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(["engine", "turn", "images", "fps_run", "wall_fps", "p50", "p95", "p99",
                     "dump_count", "max_xywh", "max_score", "crossings_025", "class_changes_025"])
    for turn in range(3):
        ort = args.root / f"{args.ort}-{turn}"
        expected, _ = timings(ort)
        for engine in [args.managed, args.ort, "openvino", "ort", "ncnn", "pytorch", "opencv"]:
            folder = args.root / f"{engine}-{turn}"
            names, times = timings(folder)
            if names != expected:
                raise ValueError(folder)
            peak_xywh = peak_score = 0.
            crossings = changes = 0
            for name in names[:5]:
                a, b = [read_tensor(root / (name + ".output")) for root in (folder, ort)]
                difference = np.abs(a - b)
                peak_xywh = max(peak_xywh, difference[:4].max())
                peak_score = max(peak_score, difference[4:].max())
                ca, cb = a[4:].max(axis=0) >= .25, b[4:].max(axis=0) >= .25
                crossings += int(np.count_nonzero(ca != cb))
                changes += int(np.count_nonzero(ca & cb & (a[4:].argmax(axis=0) != b[4:].argmax(axis=0))))
            summary = json.loads((folder / "summary.json").read_bytes())
            writer.writerow([engine, turn, len(times), 1000 / times.mean(), summary["fps"],
                             *np.percentile(times, [50, 95, 99]), len(names[:5]), peak_xywh, peak_score,
                             crossings, changes])
