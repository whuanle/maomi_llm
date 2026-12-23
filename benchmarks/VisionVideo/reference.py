"""Fixed-resource video references. CLI invocation is confined to benchmarks."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--file", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--mask", default="55")
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--decoder-threads", type=int, default=1)
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--frames", type=int, default=180)
parser.add_argument("--engines", default="ffmpeg,ffmpeg-rgb,ffmpeg-scale,opencv,pyav,pyav-rgb,pyav-ort,pyav-openvino")
parser.add_argument("--weights", type=Path, help="Ultralytics .pt corresponding to this export")
args = parser.parse_args()
mask = int(args.mask, 16)
process = psutil.Process()
process.cpu_affinity([i for i in range(mask.bit_length()) if mask & (1 << i)])
os.environ.update(OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                  OPENBLAS_NUM_THREADS="1", OPENCV_FFMPEG_THREADS=str(args.decoder_threads))
sys.path.insert(0, str(Path("artifacts/pylibs").resolve()))
import av
import cv2
import numpy as np

cv2.setNumThreads(1)
args.output.mkdir(exist_ok=True, parents=True)
model_file = args.model / "yolov8n.onnx"
versions = {"pyav": av.__version__, "opencv": cv2.__version__, "pyav_libraries": av.library_versions,
            "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
            "model_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
            "clip_sha256": hashlib.sha256(args.file.read_bytes()).hexdigest(),
            "parameters": {k: str(v) for k, v in vars(args).items()}}
engines = args.engines.split(",")
if "pyav-ort" in engines:
    import onnxruntime as ort
    versions["ort"] = ort.__version__
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = args.threads
    cfg.inter_op_num_threads = 1
    cfg.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(model_file), cfg, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
if "pyav-openvino" in engines:
    import openvino as ov
    versions["openvino"] = ov.__version__
    compiled = ov.Core().compile_model(str(model_file), "CPU", {
        "PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32",
        "INFERENCE_NUM_THREADS": args.threads, "NUM_STREAMS": "1", "ENABLE_CPU_PINNING": False})
    request = compiled.create_infer_request()
if "ultralytics" in engines:
    import torch
    import ultralytics
    versions.update(ultralytics=ultralytics.__version__, torch=torch.__version__)
    torch.set_num_threads(args.threads)
    detector = ultralytics.YOLO(str(args.weights))
    detector.predict(np.zeros((640, 640, 3), np.uint8), device="cpu", imgsz=640, rect=False, verbose=False)
    torch.set_num_threads(args.threads)


def detect(rgb, engine):
    h, w = rgb.shape[:2]
    ratio = 640 / max(h, w)
    width, height = round(w * ratio), round(h * ratio)
    x, y = (640 - width) // 2, (640 - height) // 2
    letterbox = np.full((640, 640, 3), 114, dtype=np.uint8)
    cv2.resize(rgb, (width, height), dst=letterbox[y:y + height, x:x + width])
    tensor = np.ascontiguousarray(letterbox.transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= 255
    if engine == "pyav-ort":
        prediction = session.run(None, {input_name: tensor})[0]
    else:
        prediction = request.infer([tensor], share_inputs=True, share_outputs=True)[0]
    predictions = prediction[0].T
    classes = predictions[:, 4:].argmax(axis=1)
    scores = predictions[np.arange(len(predictions)), classes + 4]
    keep = scores >= 0.25
    boxes = predictions[keep, :4].copy()
    if not len(boxes):
        return 0
    boxes[:, :2] -= boxes[:, 2:] / 2
    indices = cv2.dnn.NMSBoxesBatched(boxes.tolist(), scores[keep].tolist(), classes[keep].tolist(), 0.25, 0.45)
    selected = boxes[np.asarray(indices[:300], dtype=np.intp)]
    selected[:, 2:] += selected[:, :2]
    selected = (selected - [x, y, x, y]) / ratio
    np.clip(selected, 0, [w, h, w, h], out=selected)
    return len(selected)


def benchmark(engine):
    count = boxes = 0
    if engine.startswith("ffmpeg"):
        filters = {"ffmpeg": [], "ffmpeg-rgb": ["-vf", "format=rgb24"],
                   "ffmpeg-scale": ["-vf", "scale=640:360:flags=bilinear,format=rgb24"]}[engine]
        command = ["ffmpeg", "-hide_banner", "-loglevel", "info", "-benchmark", "-threads",
                   str(args.decoder_threads), "-filter_threads", "1", "-i", str(args.file),
                   "-an", "-frames:v", str(args.frames), *filters, "-f", "null", "-"]
        ffmpeg = subprocess.run(command, capture_output=True, text=True, check=True)
        import re
        counts = re.findall(r"frame=\s*(\d+)", ffmpeg.stderr)
        user, system, real = re.search(r"utime=(\S+)s stime=(\S+)s rtime=(\S+)s", ffmpeg.stderr).groups()
        return int(counts[-1]), 0, float(real), float(user) + float(system)
    if engine in ("opencv", "ultralytics"):
        video = cv2.VideoCapture(str(args.file), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, args.decoder_threads])
        if not video.isOpened():
            raise RuntimeError("VideoCapture failed")
        try:
            while count < args.frames:
                ok, bgr = video.read()
                if not ok:
                    break
                if engine == "ultralytics":
                    result = detector.predict(bgr, device="cpu", imgsz=640, rect=False, conf=0.25, iou=0.45,
                                              max_det=300, verbose=False)
                    boxes += len(result[0].boxes)
                count += 1
        finally:
            video.release()
    else:
        with av.open(str(args.file)) as container:
            stream = container.streams.video[0]
            stream.thread_count = args.decoder_threads
            for frame in container.decode(stream):
                if engine != "pyav":
                    rgb = frame.to_ndarray(format="rgb24")
                    if engine in ("pyav-ort", "pyav-openvino"):
                        boxes += detect(rgb, engine)
                count += 1
                if count == args.frames:
                    break
    return count, boxes, None, None


for name in engines:
    if name in ("pyav-ort", "pyav-openvino"):
        for _ in range(3):
            detect(np.zeros((640, 640, 3), dtype=np.uint8), name)
(args.output / "versions.json").write_text(json.dumps(versions, indent=2))
with (args.output / "reference.csv").open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(["round", "engine", "frames", "boxes", "seconds", "fps", "cpu_seconds", "error"])
    for trial in range(args.rounds):
        offset = trial % len(engines)
        for name in engines[offset:] + engines[:offset]:
            start, cpu = time.perf_counter(), time.process_time()
            try:
                frames, detections, wall, usage = benchmark(name)
                elapsed = wall if wall is not None else time.perf_counter() - start
                seconds = usage if usage is not None else time.process_time() - cpu
                writer.writerow([trial, name, frames, detections, elapsed, frames / elapsed, seconds, ""])
            except Exception as error:
                writer.writerow([trial, name, 0, 0, time.perf_counter() - start, 0, 0, repr(error)])
            output.flush()
