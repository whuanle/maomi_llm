"""FP32 CPU, batch 1. Feed all engines the exact saved Maomi NCHW values."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import psutil

parser = argparse.ArgumentParser()
parser.add_argument("engine", choices=["openvino", "pytorch", "ncnn", "opencv", "ort"])
parser.add_argument("turn", type=int)
parser.add_argument("--count", type=int, default=100)
parser.add_argument("--cpu", default="0,2,4,6")
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--pt", type=Path)
parser.add_argument("--root", type=Path, default=Path("artifacts/reference"))
args = parser.parse_args()
process = psutil.Process()
process.cpu_affinity(list(map(int, args.cpu.split(","))))
threads = args.threads
os.environ.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1")
sys.path.insert(0, str(Path("artifacts/pylibs").resolve()))
import numpy as np

model = "artifacts/yolov8n/yolov8n.onnx"
out = args.root / f"{args.engine}-{args.turn}"
out.mkdir(parents=True, exist_ok=True)
start = time.perf_counter()
if args.engine == "openvino":
    import openvino as ov
    version = ov.__version__
    compiled = ov.Core().compile_model(model, "CPU", {
        "INFERENCE_PRECISION_HINT": "f32", "NUM_STREAMS": "1",
        "INFERENCE_NUM_THREADS": threads, "ENABLE_CPU_PINNING": False})
    request = compiled.create_infer_request()

    def run(x):
        return request.infer([x], share_inputs=True, share_outputs=True)[0]
elif args.engine == "opencv":
    import cv2
    version = cv2.__version__
    cv2.setNumThreads(threads)
    net = cv2.dnn.readNetFromONNX(model)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def run(x):
        net.setInput(x)
        return net.forward()
elif args.engine == "ort":
    import onnxruntime as ort
    version = ort.__version__
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])

    def run(x):
        return session.run(None, {"images": x})[0]
elif args.engine == "pytorch":
    import torch
    import ultralytics
    version = [torch.__version__, ultralytics.__version__]
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    if not args.pt or hashlib.sha256(args.pt.read_bytes()).hexdigest() != "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36":
        raise ValueError("Expected the verified local YOLOv8n checkpoint")
    net = ultralytics.YOLO(str(args.pt)).model.float().eval().fuse(verbose=False)
    net.model[-1].export = True
    net.model[-1].format = "onnx"

    @torch.inference_mode()
    def run(x):
        return net(torch.from_numpy(x)).numpy()
else:
    import ncnn
    version = ncnn.__version__
    net = ncnn.Net()
    net.opt.num_threads = threads
    net.opt.use_vulkan_compute = False
    net.opt.use_fp16_storage = False
    net.opt.use_fp16_arithmetic = False
    assert net.load_param("artifacts/yolov8n/yolov8n.ncnn.param") == 0
    assert net.load_model("artifacts/yolov8n/yolov8n.ncnn.bin") == 0

    def run(x):
        with net.create_extractor() as ex:
            assert ex.input("in0", ncnn.Mat(x, batch_index=0)) == 0
            status, result = ex.extract("out0")
            assert status == 0
            return result.numpy(batch_index=0).copy()


def read(name):
    return np.fromfile(Path("artifacts/tensors") / (name + ".input"), np.float32).reshape(1, 3, 640, 640)


load_ms = 1000 * (time.perf_counter() - start)
for name in Path("artifacts/coco/warm0.txt").read_text().splitlines():
    run(read(name))
names = Path(f"artifacts/coco/test{args.turn}.txt").read_text().splitlines()[:args.count]
inputs = [read(name) for name in names]
rows = []
cpu = time.process_time()
start = time.perf_counter()
for name, x in zip(names, inputs):
    before = time.perf_counter_ns()
    prediction = run(x)
    elapsed = (time.perf_counter_ns() - before) / 1e6
    if prediction.shape != (1, 84, 8400):
        raise ValueError(prediction.shape)
    rows.append([name, elapsed, float(prediction[0, 0, 0]), float(prediction[0, 4, 0])])
seconds = time.perf_counter() - start
cpu_ms = (time.process_time() - cpu) * 1000
for name, x in list(zip(names, inputs))[:5]:
    result = run(x)
    if not np.isfinite(result).all():
        raise ValueError(name)
    result.tofile(out / (name + ".output"))
with (out / "samples.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["file", "infer_ms", "x0", "person0"])
    writer.writerows(rows)
summary = dict(engine=args.engine, version=version, loadMs=load_ms, threads=threads,
               affinity=process.cpu_affinity(), samples=len(rows), seconds=seconds, cpuMs=cpu_ms,
               peakBytes=getattr(process.memory_info(), "peak_wset", None), fps=len(rows) / seconds)
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print(summary, flush=True)
