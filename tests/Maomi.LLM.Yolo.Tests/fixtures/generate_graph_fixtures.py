"""Generate deterministic YOLO-operator ONNX compatibility fixtures."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper


FOLDER = Path(__file__).parent


def int_constant(name: str, values: list[int]):
    return helper.make_node(
        "Constant",
        [],
        [name],
        value=helper.make_tensor(
            name=f"{name}_value",
            data_type=onnx.TensorProto.INT64,
            dims=[len(values)],
            vals=values,
        ),
    )


def save(name: str, input_shape: list[int], output_shape: list[int], nodes, initializers=()):
    graph = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, output_shape)],
        list(initializers),
    )
    model = helper.make_model(
        graph,
        ir_version=8,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    onnx.checker.check_model(model)
    onnx.save(model, FOLDER / f"{name}.onnx")


save(
    "yolo_split_two",
    [1, 4, 2, 2],
    [1, 2, 2, 2],
    [
        int_constant("sizes", [2, 2]),
        helper.make_node("Split", ["x", "sizes"], ["left", "right"], axis=1),
        helper.make_node("Add", ["left", "right"], ["sum"]),
        helper.make_node("Softmax", ["sum"], ["y"], axis=1),
    ],
)

save(
    "yolo_split_three",
    [1, 3, 2, 2],
    [1, 3, 2, 2],
    [
        int_constant("sizes", [1, 1, 1]),
        helper.make_node("Split", ["x", "sizes"], ["q", "k", "v"], axis=1),
        helper.make_node("Concat", ["q", "k", "v"], ["joined"], axis=1),
        helper.make_node("Softmax", ["joined"], ["y"], axis=1),
    ],
)

save(
    "yolo_shape_slice",
    [1, 4, 2, 2],
    [1, 2, 2, 2],
    [
        helper.make_node("Shape", ["x"], ["shape"]),
        int_constant("index", [1]),
        int_constant("zero", [0]),
        int_constant("one", [1]),
        int_constant("two", [2]),
        int_constant("axes", [1]),
        helper.make_node("Gather", ["shape", "index"], ["extent"], axis=0),
        helper.make_node("Add", ["extent", "one"], ["half_plus"]),
        helper.make_node("Div", ["half_plus", "two"], ["half_rounded"]),
        helper.make_node("Mul", ["half_rounded", "one"], ["end"]),
        helper.make_node("Slice", ["x", "zero", "end", "axes"], ["y"]),
    ],
)

save(
    "yolo_resize_optional_roi",
    [1, 1, 2, 2],
    [1, 1, 4, 4],
    [
        helper.make_node(
            "Constant",
            [],
            ["scales"],
            value=helper.make_tensor(
                "scales_value",
                onnx.TensorProto.FLOAT,
                [4],
                [1.0, 1.0, 2.0, 2.0],
            ),
        ),
        helper.make_node(
            "Resize",
            ["x", "", "scales"],
            ["y"],
            mode="nearest",
            coordinate_transformation_mode="asymmetric",
            nearest_mode="floor",
            cubic_coeff_a=-0.75,
        ),
    ],
)

save(
    "yolo_session_fixed",
    [1, 3, 640, 640],
    [1, 6, 2],
    [
        helper.make_node("Flatten", ["x"], ["flat"], axis=1),
        helper.make_node("Slice", ["flat", "starts", "ends", "axes"], ["prefix"]),
        helper.make_node("Mul", ["prefix", "zero_scale"], ["zeroed"]),
        helper.make_node("Add", ["zeroed", "fixed"], ["flat_output"]),
        helper.make_node("Reshape", ["flat_output", "output_shape"], ["y"]),
    ],
    [
        helper.make_tensor("starts", onnx.TensorProto.INT64, [1], [0]),
        helper.make_tensor("ends", onnx.TensorProto.INT64, [1], [12]),
        helper.make_tensor("axes", onnx.TensorProto.INT64, [1], [1]),
        helper.make_tensor("zero_scale", onnx.TensorProto.FLOAT, [], [0.0]),
        helper.make_tensor(
            "fixed",
            onnx.TensorProto.FLOAT,
            [1, 12],
            [32, 320, 176, 320, 64, 128, 32, 64, 0.9, 0.2, 0.1, 0.8],
        ),
        helper.make_tensor("output_shape", onnx.TensorProto.INT64, [3], [1, 6, 2]),
    ],
)
