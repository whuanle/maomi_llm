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


def save(name, inputs, output, shape, nodes, constants, opset=11):
    graph = h.make_graph(
        nodes, name, [h.make_tensor_value_info("x", 1, inputs)],
        [h.make_tensor_value_info(output, 1, shape)], constants
    )
    model = h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", opset)])
    onnx.checker.check_model(model)
    onnx.save(model, folder / (name + ".onnx"))


# Legacy Paddle recognition graphs combine anonymous axes, scalar Clip
# and short INT32 shape expressions before converting back to INT64.
save("paddle_shape", [-1, 3, "?", "?"], "y", [-1, -1], [
    node("Clip", "c", "x", "lo", "hi"),
    node("Shape", "dims", "c"),
    node("Cast", "dims32", "dims", to=6),
    node("Slice", "batch", "dims32", "start", "end"),
    node("Cast", "batch64", "batch", to=7),
    node("Cast", "rest64", "rest", to=7),
    node("Concat", "shape", "batch64", "rest64", axis=0),
    node("Reshape", "y", "c", "shape"),
], [
    tensor("lo", 0), tensor("hi", 6),
    onnx.numpy_helper.from_array(np.array([0], dtype=np.int64), "start"),
    onnx.numpy_helper.from_array(np.array([1], dtype=np.int64), "end"),
    onnx.numpy_helper.from_array(np.array([-1], dtype=np.int32), "rest"),
])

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


# Tiny/Small text detector primitive operations, including the unused empty ROI.
save("db_resize", [1, 1, 1, 2], "y", [1, 1, 4, 8], [
    node("Resize", "up", "x", "roi", "scales", mode="nearest",
         coordinate_transformation_mode="asymmetric", nearest_mode="floor"),
    node("ConvTranspose", "y", "up", "w", strides=[2, 2]),
], [tensor("roi", []), tensor("scales", [1, 1, 2, 2]), tensor("w", [[[[1, 2], [3, 4]]]])])
save("same_pool", [1, 1, 2, 2], "y", [1, 1, 2, 2], [
    node("Conv", "p", "x", "w", auto_pad="SAME_LOWER"),
    node("MaxPool", "y", "p", kernel_shape=[2, 2], auto_pad="SAME_UPPER"),
], [tensor("w", [[[[0, 0], [0, 1]]]])])
save("hard_swish", [11], "y", [11], [
    node("HardSwish", "y", "x"),
], [], opset=14)
save("constant_of_shape", [1], "y", [1, 2, 3], [
    node("ConstantOfShape", "state", "shape", value=h.make_tensor("fill", 1, [1], [0.0])),
    node("Identity", "y", "state"),
], [onnx.numpy_helper.from_array(np.array([1, 2, 3], dtype=np.int64), "shape")])

lstm_w = ((np.arange(2 * 8 * 2) % 7 - 3) / 10).reshape(2, 8, 2)
lstm_r = ((np.arange(2 * 8 * 2) % 9 - 4) / 13).reshape(2, 8, 2)
lstm_b = ((np.arange(2 * 16) % 11 - 5) / 19).reshape(2, 16)
lstm_graph = h.make_graph([
    h.make_node("ConstantOfShape", ["state_shape"], ["state"],
                value=h.make_tensor("state_fill", 1, [1], [0.0])),
    h.make_node("LSTM", ["x", "w", "r", "b", "", "state", "state"],
                ["y", "final_h", "final_c"], direction="bidirectional", hidden_size=2),
], "lstm_bidirectional", [h.make_tensor_value_info("x", 1, [3, 1, 2])],
    [h.make_tensor_value_info("y", 1, [3, 2, 1, 2])], [
        tensor("w", lstm_w), tensor("r", lstm_r), tensor("b", lstm_b),
        onnx.numpy_helper.from_array(np.array([2, 1, 2], dtype=np.int64), "state_shape"),
    ])
lstm_model = h.make_model(lstm_graph, ir_version=8, opset_imports=[h.make_opsetid("", 11)])
onnx.checker.check_model(lstm_model)
onnx.save(lstm_model, folder / "lstm_bidirectional.onnx")
for name, direction, with_bias in [("lstm_forward", "forward", False), ("lstm_reverse", "reverse", True)]:
    inputs = ["x", "w", "r"] + (["b"] if with_bias else [])
    graph = h.make_graph([
        h.make_node("LSTM", inputs, ["y"], direction=direction, hidden_size=2),
    ], name, [h.make_tensor_value_info("x", 1, [3, 1, 2])],
        [h.make_tensor_value_info("y", 1, [3, 1, 1, 2])], [
            tensor("w", lstm_w[:1]), tensor("r", lstm_r[:1]),
        ] + ([tensor("b", lstm_b[:1])] if with_bias else []))
    model = h.make_model(graph, ir_version=8, opset_imports=[h.make_opsetid("", 11)])
    onnx.checker.check_model(model)
    onnx.save(model, folder / (name + ".onnx"))

# Odd width, partial input-channel tile, asymmetric padding and both strides.
# Include enough work to exercise the session's shared CPU budget.
rng = np.random.default_rng(42)


def weights(name, shape, scale):
    return tensor(name, rng.uniform(-scale, scale, shape))


save("image_blocks", [1, 20, 63, 79], "y", [1, 4, 64, 80], [
    node("Conv", "stem", "x", "a", "bias", auto_pad="SAME_UPPER"),
    node("Relu", "relu", "stem"),
    node("MaxPool", "pool", "relu", kernel_shape=[2, 2], auto_pad="SAME_UPPER"),
    node("Conv", "down", "pool", "b", pads=[1]*4, strides=[2, 2]),
    node("Conv", "u", "down", "d3", group=32, pads=[1]*4),
    node("Conv", "v", "u", "d5", "db", group=32, pads=[2]*4),
    node("Conv", "z", "v", "d7", group=32, pads=[3]*4),
    node("Conv", "mix", "z", "p", "db"),
    node("ConvTranspose", "y", "mix", "up", strides=[2, 2]),
], [
    weights("a", (16, 20, 2, 2), 0.18), weights("bias", 16, 0.2),
    weights("b", (32, 16, 3, 3), 0.12), weights("db", 32, 0.1),
    weights("d3", (32, 1, 3, 3), 0.5), weights("d5", (32, 1, 5, 5), 0.3),
    weights("d7", (32, 1, 7, 7), 0.22), weights("p", (32, 32, 1, 1), 0.3),
    weights("up", (32, 4, 2, 2), 0.3),
])
save("pool_edges", [1, 2, 3, 21], "y", [1, 2, 3, 21], [
    node("MaxPool", "y", "x", kernel_shape=[2, 2], auto_pad="SAME_UPPER"),
], [])

# A second consumer of the first projection must prevent gate fusion.
# The 132-channel projection crosses the 128-input block boundary.
pair_weights = [
    weights("fc1", (32, 32, 1, 1), 0.14), weights("b1", 32, 0.1),
    weights("fc2", (32, 32, 1, 1), 0.14), weights("b2", 32, 0.1),
    tensor("div", np.sqrt(2)), tensor("one", 1.0), tensor("half", 0.5),
    weights("factor", (1, 32, 1, 1), 0.9),
]
for branched in (False, True):
    save("gate_branch" if branched else "gate_pair", [1, 32, 64, 64], "y", [1, 32, 64, 64], [
        node("Conv", "a", "x", "fc1", "b1"),
        node("Div", "d", "a", "div"),
        node("Erf", "e", "d"),
        node("Add", "u", "e", "one"),
        node("Mul", "v", "a", "u"),
        node("Mul", "scaled", "v", "half"),
        node("Conv", "b", "scaled", "fc2", "b2"),
        node("Add", "sum", "b", "a" if branched else "x"),
        node("Relu", "r", "sum"),
        node("MaxPool", "m", "r", kernel_shape=[2, 2], auto_pad="SAME_UPPER"),
        node("Mul", "g", "m", "factor"),
        node("ReduceMean", "avg", "g", axes=[2, 3], keepdims=1),
        node("Add", "y", "g", "avg"),
    ], pair_weights)
save("pointwise_blocks", [1, 132, 32, 32], "y", [1, 16, 32, 32], [
    node("Conv", "y", "x", "w"),
], [weights("w", (16, 132, 1, 1), 0.12)])

# Detector joins, channel residuals and the two stride-two projections.
rng = np.random.default_rng(64)
save("pool_join", [1, 3, 96, 96], "y", [1, 16, 96, 96], [
    node("Conv", "a", "x", "w", pads=[1]*4),
    node("Relu", "r", "a"),
    node("MaxPool", "m", "a", kernel_shape=[2, 2], auto_pad="SAME_UPPER"),
    node("Concat", "joined", "m", "r", axis=1),
    node("Sigmoid", "y", "joined"),
], [weights("w", (8, 3, 3, 3), 0.16)])


def enlarge(name, x):
    return node("Resize", name, x, "roi", "scales", mode="nearest",
                coordinate_transformation_mode="asymmetric", nearest_mode="floor")


save("pyramid_join", [1, 4, 48, 48], "y", [1, 32, 96, 96], [
    node("Conv", "a", "x", "w", pads=[1]*4),
    enlarge("base", "a"),
    node("Mul", "scaled", "base", "factor"),
    node("Add", "res", "base", "scaled"),
    enlarge("up", "a"),
    node("Add", "merged", "res", "up"),
    node("Relu", "pos", "a"),
    node("Mul", "neg", "a", "minus"),
    enlarge("u", "pos"), enlarge("v", "neg"), enlarge("z", "a"),
    node("Concat", "y", "u", "v", "z", "merged", axis=1),
], [weights("w", (8, 4, 3, 3), 0.18), weights("factor", (1, 8, 1, 1), 0.45),
    tensor("minus", -1), tensor("roi", []), tensor("scales", [1, 1, 2, 2])])
save("upsample_pair", [1, 8, 48, 48], "y", [1, 1, 192, 192], [
    node("ConvTranspose", "a", "x", "w1", strides=[2, 2]),
    node("Add", "b", "a", "b1"),
    node("Relu", "r", "b"),
    node("ConvTranspose", "c", "r", "w2", strides=[2, 2]),
    node("Add", "out", "c", "b2"),
    node("ReduceMean", "avg", "x", axes=[1, 2, 3], keepdims=1),
    node("Add", "y", "out", "avg"),
], [weights("w1", (8, 12, 2, 2), 0.15), weights("b1", (1, 12, 1, 1), 0.2),
    weights("w2", (12, 1, 2, 2), 0.3), tensor("b2", 0.2)])

# Hidden channels cross two 96-channel tiles. The residual keeps the input live.
save("wide_gate", [1, 32, 16, 16], "y", [1, 32, 16, 16], [
    node("Conv", "a", "x", "w1"),
    node("Div", "d", "a", "div"),
    node("Erf", "e", "d"),
    node("Add", "u", "e", "one"),
    node("Mul", "v", "a", "u"),
    node("Mul", "scaled", "v", "half"),
    node("Conv", "b", "scaled", "w2"),
    node("Add", "y", "x", "b"),
], [weights("w1", (192, 32, 1, 1), 0.13), weights("w2", (32, 192, 1, 1), 0.11),
    tensor("div", np.sqrt(2)), tensor("one", 1.0), tensor("half", 0.5)])
