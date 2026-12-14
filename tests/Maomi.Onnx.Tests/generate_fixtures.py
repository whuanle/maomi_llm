"""Regenerate deterministic ONNX test fixtures with Python, numpy and onnx."""
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h

folder = Path(__file__).parent / "Fixtures"
folder.mkdir(exist_ok=True)


def tensor(name, value):
    return onnx.numpy_helper.from_array(np.asarray(value, dtype=np.float32), name)


def node(op, output, *inputs, **attrs):
    return h.make_node(op, list(inputs), [output], **attrs)


def save(name, inputs, output, shape, nodes, constants):
    graph = h.make_graph(
        nodes, name, [h.make_tensor_value_info("x", 1, inputs)],
        [h.make_tensor_value_info(output, 1, shape)], constants
    )
    model = h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 11)])
    onnx.checker.check_model(model)
    onnx.save(model, folder / (name + ".onnx"))


w = ((np.arange(144) % 7 - 3) / 16).reshape(16, 1, 3, 3)
constants = [
    tensor("w", w), tensor("d", w[::-1]), tensor("b", np.arange(16).reshape(1, 16, 1, 1) / 16),
    tensor("s", 0.75), tensor("k", 0.25),
]
ops = [
    node("Conv", "c", "x", "w", pads=[1]*4),
    node("Conv", "depth", "c", "d", group=16, pads=[1]*4),
    node("Add", "v", "depth", "b"),
    node("Mul", "a", "s", "v"),
    node("Identity", "aa", "a"),
    node("Add", "z", "aa", "k"),
    node("HardSigmoid", "gate", "z"),
    node("Mul", "u", "gate", "z"),
    node("Mul", "t", "s", "u"),
    node("Add", "act", "t", "k"),
    node("Div", "q", "act", "s"),
    node("Erf", "r", "q"),
    node("Add", "e", "r", "k"),
    node("Mul", "val", "act", "e"),
    node("AveragePool", "pool", "val", kernel_shape=[2, 2], strides=[2, 2]),
]
save("channels", [1, 1, 4, 6], "pool", [1, 16, 2, 3], ops, constants)
# Cover adjacent-channel normalization, both reduction precisions and planar output.
save("reductions", [1, 1, 3, 6], "result", [1, 16, 1, 3], [
    node("Conv", "c", "x", "w", pads=[1] * 4),
    node("BatchNormalization", "norm", "c", "scale", "bias", "mean", "var"),
    node("Mul", "scaled", "norm", "s"),
    node("Add", "residual", "scaled", "c"),
    node("GlobalAveragePool", "one", "residual"),
    node("ReduceMean", "two", "norm", axes=[2, 3], keepdims=1),
    node("Add", "a", "residual", "one"),
    node("Mul", "y", "a", "two"),
    node("AveragePool", "result", "y", kernel_shape=[3, 2], strides=[3, 2]),
], [
    tensor("w", w), tensor("scale", np.arange(16) / 16),
    tensor("bias", np.arange(16) / 64), tensor("mean", np.arange(16) / 32),
    tensor("var", (1 + np.arange(16)) / 16), tensor("s", 0.5),
])
# The original activation and an Erf intermediate escape past pooling.
save("branch", [1, 1, 4, 6], "sum", [1, 16, 4, 6], ops + [
    node("Add", "sum", "aa", "q")
], constants)
# A narrow projection with a shared right matrix and an adjacent bias.
# Keep a second consumer in the other graph to forbid fusion.
for name in ("encoder", "encoder_branch"):
    ops = [node("MatMul", "m", "x", "w"), node("Add", "y", "m", "b")]
    if name == "encoder_branch":
        ops.append(node("Add", "z", "m", "y"))
    save(name, [2, 8, 12], ops[-1].output[0], [2, 8, 16], ops, [
        tensor("w", (np.arange(12 * 16).reshape(12, 16) % 11 - 5) / 17),
        tensor("b", np.arange(16) / 23),
    ])
columns = 1027
save("wide", [9, 3], "p", [9, columns], [
    node("MatMul", "m", "x", "w"),
    node("Add", "y", "m", "b"),
    node("Softmax", "p", "y", axis=1),
], [
    tensor("w", (np.arange(3 * columns).reshape(3, columns) % 19 - 9) / 8),
    tensor("b", np.arange(columns) % 3),
])

# A logit just below the maximum rounds to the same probability at class 0.
save("tie", [8, 1], "p", [1, 8, columns], [
    node("Gemm", "m", "x", "w", "b"),
    node("Reshape", "y", "m", "shape"),
    node("Softmax", "p", "y", axis=2),
], [
    tensor("w", np.zeros((1, columns))),
    tensor("b", [-1e-9, 0] + [-1] * (columns - 2)),
    onnx.numpy_helper.from_array(np.array([1, 8, columns], dtype=np.int64), "shape"),
])
# Last axis is still wide, but combines two logits rows. Streaming is unsafe.
save("reshape", [8, 1], "p", [4, 2 * columns], [
    node("Gemm", "m", "x", "w", "b"),
    node("Reshape", "y", "m", "shape"),
    node("Softmax", "p", "y", axis=1),
], [
    tensor("w", np.ones((1, columns))),
    tensor("b", np.zeros(columns)),
    onnx.numpy_helper.from_array(np.array([4, 2 * columns], dtype=np.int64), "shape"),
])
