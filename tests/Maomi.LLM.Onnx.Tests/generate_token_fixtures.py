"""Small independently checkable graphs for the INT64 input path."""
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h
from onnx.numpy_helper import from_array

folder = Path(__file__).parent / "Fixtures"
folder.mkdir(exist_ok=True)
shape = ["batch", "sequence"]
feeds = [h.make_tensor_value_info(name, 7, shape) for name in ("ids", "mask", "types")]
constants = [
    from_array(np.arange(15, dtype=np.float32).reshape(5, 3), "table"),
    from_array(np.array([2], dtype=np.int64), "axis"),
    from_array(np.arange(96, dtype=np.float32).reshape(3, 32) % 9 - 4, "weights"),
    from_array(np.arange(32, dtype=np.float32) - 10, "bias"),
]
for shared in (False, True):
    name = "tokens_shared" if shared else "tokens"
    nodes = [
        h.make_node("Gather", ["table", "ids"], ["words"]),
        h.make_node("Gather", ["table", "types"], ["segments"]),
        h.make_node("Add", ["words", "segments"], ["sum"]),
        h.make_node("Cast", ["mask"], ["float_mask"], to=1),
        h.make_node("Unsqueeze", ["float_mask", "axis"], ["broadcast"]),
        h.make_node("Mul", ["sum", "broadcast"], ["masked"]),
        h.make_node("MatMul", ["masked", "weights"], ["product"]),
        h.make_node("Add", ["bias", "product"], ["biased"]),
    ]
    if shared:
        nodes.append(h.make_node("Add", ["biased", "product"], ["result"]))
    output = h.make_tensor_value_info("result" if shared else "biased", 1, shape + [32])
    graph = h.make_graph(nodes, name, feeds, [output], constants)
    model = h.make_model(graph, ir_version=7, opset_imports=[h.make_opsetid("", 14)])
    onnx.checker.check_model(model)
    onnx.save(model, folder / (name + ".onnx"))

# Derive [batch, 1, sequence, sequence] from the concrete feed and repeat
# the key mask for each query. Include the actual MiniLM shape-expression ops.
constants = [
    from_array(np.array([1, 2], dtype=np.int64), "axes"),
    from_array(np.array(1, dtype=np.int64), "sequence_index"),
    from_array(np.array([0], dtype=np.int64), "axis_zero"),
    from_array(np.array([4], dtype=np.int64), "four"),
    from_array(np.array(-1, dtype=np.int64), "negative"),
    from_array(np.array(1, dtype=np.float32), "one"),
]
nodes = [
    h.make_node("Unsqueeze", ["mask", "axes"], ["keys"]),
    h.make_node("Shape", ["mask"], ["dims"]),
    h.make_node("Gather", ["dims", "sequence_index"], ["length"]),
    h.make_node("Unsqueeze", ["length", "axis_zero"], ["seq"]),
    h.make_node("ConstantOfShape", ["four"], ["ones"], value=h.make_tensor("fill", 7, [1], [1])),
    h.make_node("Mul", ["ones", "negative"], ["negatives"]),
    h.make_node("Concat", ["seq", "seq"], ["square"], axis=0),
    h.make_node("Concat", ["seq", "seq", "square"], ["sizes"], axis=0),
    h.make_node("Equal", ["ones", "negatives"], ["test"]),
    h.make_node("Where", ["test", "sizes", "ones"], ["unit"]),
    h.make_node("Slice", ["unit", "axis_zero", "end"], ["prefix"]),
    h.make_node("Concat", ["prefix", "square"], ["target"], axis=0),
    h.make_node("Expand", ["keys", "target"], ["expanded"]),
    h.make_node("Cast", ["expanded"], ["condition"], to=9),
    h.make_node("Cast", ["expanded"], ["values"], to=1),
    h.make_node("Where", ["condition", "one", "values"], ["output"]),
]
constants.append(from_array(np.array([2], dtype=np.int64), "end"))
graph = h.make_graph(nodes, "mask", [feeds[1]], [
    h.make_tensor_value_info("output", 1, ["batch", 1, "sequence", "sequence"])], constants)
model = h.make_model(graph, ir_version=7, opset_imports=[h.make_opsetid("", 14)])
onnx.checker.check_model(model)
onnx.save(model, folder / "token_mask.onnx")

# Two distinct attention heads, with the second graph broadcasting one key head.
for broadcast in (False, True):
    name = "token_attention" + ("_broadcast" if broadcast else "")
    table = np.arange(7 * 16, dtype=np.float32).reshape(7, 16) % 13 - 6
    constants = [
        from_array(table / 4, "table"),
        from_array(np.array([0, 0, 2, 8], dtype=np.int64), "shape"),
    ]
    nodes = [
        h.make_node("Gather", ["table", "ids"], ["vectors"]),
        h.make_node("Reshape", ["vectors", "shape"], ["heads"]),
        h.make_node("Transpose", ["heads"], ["query"], perm=[0, 2, 1, 3]),
    ]
    if broadcast:
        constants.extend(from_array(np.array([i], dtype=np.int64), key)
                         for i, key in [(0, "zero"), (1, "one"), (2, "axis")])
        nodes.append(h.make_node("Slice", ["heads", "zero", "one", "axis"], ["first"]))
    nodes.extend([
        h.make_node("Transpose", ["first" if broadcast else "heads"], ["key"], perm=[0, 2, 3, 1]),
        h.make_node("MatMul", ["query", "key"], ["scores"]),
        h.make_node("Softmax", ["scores"], ["probabilities"], axis=-1),
    ])
    output = h.make_tensor_value_info("probabilities", 1, ["batch", 2, "sequence", "sequence"])
    graph = h.make_graph(nodes, name, [feeds[0]], [output], constants)
    model = h.make_model(graph, ir_version=7, opset_imports=[h.make_opsetid("", 14)])
    onnx.checker.check_model(model)
    onnx.save(model, folder / (name + ".onnx"))

# BGE's post-dot division and MiniLM's already scaled operands. Include a
# shared probability tensor and a graph that exposes probabilities directly.
for variant in ("scaled", "plain", "shared", "export"):
    name = "token_context_" + variant
    constants = [
        from_array((np.arange(7 * 32, dtype=np.float32).reshape(7, 32) % 13 - 6) / 8, "table"),
        from_array(np.array([0, 0, 2, 16], dtype=np.int64), "shape"),
        from_array(np.array([1, 2], dtype=np.int64), "axes"),
        from_array(np.array(3, dtype=np.float32), "scale"),
    ]
    nodes = [
        h.make_node("Cast", ["mask"], ["float_mask"], to=1),
        h.make_node("Unsqueeze", ["float_mask", "axes"], ["key_bias"]),
    ]
    if variant == "plain":
        constants.append(from_array(np.array([1, 3], dtype=np.int64), "row_axes"))
        nodes.extend([
            h.make_node("Cast", ["ids"], ["fids"], to=1),
            h.make_node("Unsqueeze", ["fids", "row_axes"], ["row_factor"]),
            h.make_node("Mul", ["key_bias", "row_factor"], ["matrix_bias"]),
        ])
    nodes.extend([
        h.make_node("Gather", ["table", "ids"], ["vectors"]),
        h.make_node("Reshape", ["vectors", "shape"], ["heads"]),
        h.make_node("Transpose", ["heads"], ["query"], perm=[0, 2, 1, 3]),
        h.make_node("Transpose", ["heads"], ["key"], perm=[0, 2, 3, 1]),
        h.make_node("Mul", ["query", "scale"], ["values"]),
        h.make_node("MatMul", ["query", "key"], ["scores"]),
    ])
    if variant != "plain":
        nodes.append(h.make_node("Div", ["scores", "scale"], ["scaled"]))
    nodes.extend([
        h.make_node("Add", ["scores", "matrix_bias"] if variant == "plain" else ["scaled", "key_bias"], ["masked"]),
        h.make_node("Softmax", ["masked"], ["prob"], axis=-1),
        h.make_node("MatMul", ["prob", "values"], ["context"]),
    ])
    if variant == "shared":
        nodes.append(h.make_node("MatMul", ["prob", "query"], ["second"]))
        nodes.append(h.make_node("Add", ["context", "second"], ["sum"]))
    result = {"export": "prob", "shared": "sum"}.get(variant, "context")
    cols = "sequence" if variant == "export" else 16
    output = h.make_tensor_value_info(result, 1, ["batch", 2, "sequence", cols])
    graph = h.make_graph(nodes, name, feeds[:2], [output], constants)
    model = h.make_model(graph, ir_version=7, opset_imports=[h.make_opsetid("", 14)])
    onnx.checker.check_model(model)
    onnx.save(model, folder / (name + ".onnx"))
