"""Generate an experimental ORT Conv QDQ model from separate tuning inputs.

The FP32 source package and application model catalog are never modified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import psutil


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(args):
    psutil.Process().cpu_affinity([int(c) for c in args.cpu.split(",")])
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    names = (args.coco / "tune0.txt").read_text().splitlines()
    if len(set(names)) != 100 or set(names).intersection((args.coco / "test0.txt").read_text().splitlines()):
        raise ValueError("Expect 100 distinct calibration images outside the performance split")

    class Calibration(CalibrationDataReader):
        def __init__(self):
            self.paths = iter(names)

        def get_next(self):
            name = next(self.paths, None)
            if not name:
                return None
            raw = np.fromfile(args.tensors / (name + ".input"), dtype=np.float32)
            return {"images": raw.reshape(1, 3, 640, 640)}

    args.out.mkdir(parents=True, exist_ok=False)
    original = args.model / "yolov8n.onnx"
    prepared = args.out / "shapes.onnx"
    result = args.out / "yolov8n.onnx"
    quant_pre_process(str(original), str(prepared), skip_optimization=True)
    graph = onnx.load(prepared).graph
    # Keep the box distribution projection and optionally the whole detection head in FP32.
    skip = [n.name for n in graph.node if n.op_type == "Conv" and
            ("/dfl/" in n.name or (args.float_head and "/model.22/" in n.name))]
    quantize_static(prepared, result, Calibration(), quant_format=QuantFormat.QDQ,
                    op_types_to_quantize=["Conv"], nodes_to_exclude=skip, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
    onnx.checker.check_model(str(result))
    meta = json.loads((args.model / "meta.json").read_bytes())
    if sha256(original) != meta["onnx"]["sha256"]:
        raise ValueError("Source graph hash mismatch")
    # export describes the original FP32 Ultralytics export. Record the separate
    # post-training transformation explicitly, retaining its FP32 input/output.
    meta["quantization"] = dict(type="INT8 QDQ", calibration="MinMax", per_channel=True,
                                original_sha256=sha256(original), excluded=skip, ort=ort.__version__,
                                onnx=onnx.__version__, images=names)
    meta["onnx"].update(sha256=sha256(result), bytes=result.stat().st_size)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    shutil.copyfile(args.model / "labels.txt", args.out / "labels.txt")
    print(result, result.stat().st_size, len(skip), sha256(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tensors", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, default=Path("artifacts/yolov8n"))
    parser.add_argument("--coco", type=Path, default=Path("artifacts/coco"))
    parser.add_argument("--cpu", default="0,2,4,6")
    parser.add_argument("--float-head", action="store_true")
    generate(parser.parse_args())
