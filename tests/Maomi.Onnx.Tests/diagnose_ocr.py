"""Localize v5 probability drift by splicing Maomi intermediate tensors into ORT."""
import csv
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def run(net, x):
    return np.concatenate([net.run(None, {net.get_inputs()[0].name: a[None]})[0] for a in x])


def part(model, nodes, x, y):
    used = {i for node in nodes for i in node.input}
    weights = [w for w in model.graph.initializer if w.name in used]
    graph = onnx.helper.make_graph(nodes, "cut", [x], [y], weights)
    return onnx.helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)


def compare(app, folder, aligned, tmp, writer):
    indices = [105, 123]
    data = np.memmap(aligned / "input.bin", np.float32, "r").reshape(-1, 3, 48, 320)[indices]
    data.tofile(tmp / "input.bin")
    for tag, file in [("strict", "original.onnx"), ("static", "static-48x320.onnx")]:
        model = onnx.load(folder / file)
        graph = model.graph
        oracle = run(session(model), data)
        full = np.memmap(aligned / f"v5-{tag}.bin", np.float32, "r").reshape(-1, 40, 18385)[indices]
        for op, shape in [("AveragePool", [1, 480, 1, 40]), ("Transpose", [1, 40, 120])]:
            cut = max(i for i, node in enumerate(graph.node) if node.op_type == op)
            boundary = onnx.helper.make_tensor_value_info(graph.node[cut].output[0], 1, shape)
            first = part(model, graph.node[:cut + 1], graph.input[0], boundary)
            last = part(model, graph.node[cut + 1:], boundary, graph.output[0])
            onnx.save(first, tmp / "prefix.onnx")
            subprocess.run([app, tmp / "prefix.onnx", tmp / "input.bin", tmp / "prefix.bin"], check=True)
            native = np.fromfile(tmp / "prefix.bin", np.float32).reshape(-1, *shape[1:])
            middle = run(session(first), data)
            suffix = session(last)
            control = run(suffix, middle)
            splice = run(suffix, native)
            for j, index in enumerate(indices):
                def diff(a, b):
                    return float(np.abs(a[j] - b[j]).max())
                writer.writerow([tag, index, op, diff(native, middle), diff(control, oracle),
                                 diff(splice, oracle), diff(splice, full), diff(full, oracle)])


if __name__ == "__main__":
    app, folder, aligned, output = map(Path, sys.argv[1:])
    with TemporaryDirectory() as tmp, output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["mode", "row", "cut", "intermediate_delta", "ort_split_delta",
                         "splice_vs_ort", "splice_vs_maomi", "maomi_vs_ort"])
        compare(app, folder, aligned, Path(tmp), writer)
