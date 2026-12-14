"""Make bounded, exactly checkable token projection graphs outside the source tree."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h
from onnx.numpy_helper import from_array

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
out = parser.parse_args().out
out.mkdir(exist_ok=True, parents=True)

for k, n in [(257, 48), (8192, 16), (384, 384), (384, 1536), (1536, 384),
             (255, 256), (256, 240), (256, 256), (257, 272), (383, 512), (8192, 256)]:
    table = (np.arange(7 * k).reshape(7, k) % 13 - 6).astype(np.float32)
    weights = (np.arange(k * n).reshape(k, n) % 17 - 8).astype(np.float32)
    bias = (np.arange(n) % 29 - 14).astype(np.float32)
    nodes = [
        h.make_node("Gather", ["table", "ids"], ["x"]),
        h.make_node("MatMul", ["x", "weights"], ["product"]),
        h.make_node("Add", ["product", "bias"], ["y"]),
    ]
    graph = h.make_graph(nodes, "projection",
                         [h.make_tensor_value_info("ids", 7, ["batch", "sequence"])],
                         [h.make_tensor_value_info("y", 1, ["batch", "sequence", n])],
                         [from_array(table, "table"), from_array(weights, "weights"), from_array(bias, "bias")])
    model = h.make_model(graph, ir_version=7, opset_imports=[h.make_opsetid("", 14)])
    onnx.checker.check_model(model)
    onnx.save(model, out / f"projection-{k}-{n}.onnx")
