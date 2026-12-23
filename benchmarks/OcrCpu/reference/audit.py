"""Export upstream parameters in each engine's own environment and audit converted weights."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def extract(root, task):
    import paddle

    paddle.enable_static()
    source = root / ("ch_PP-OCRv4_rec_infer" if task == "rec" else "v6det") / "inference"
    program, _, _ = paddle.static.load_inference_model(str(source), paddle.static.Executor(paddle.CPUPlace()))
    scope = paddle.static.global_scope()
    if task == "rec":
        names = [x.name for x in program.list_vars() if x.persistable and x.name not in ("feed", "fetch")]
        ops = [dict(type=x.type, inputs={k: x.input(k) for k in x.input_names},
                    outputs={k: x.output(k) for k in x.output_names},
                    eps=x.attr("epsilon") if x.type == "batch_norm" else None)
               for x in program.global_block().ops]
        (root / "rec.ops.json").write_text(json.dumps(ops, indent=2), encoding="utf-8")
    else:
        ops = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))["program"]["regions"][0]["blocks"][0]["ops"]
        names = [op["A"][3] for op in ops if op["#"] == "p"]
    values = {k: np.array(scope.find_var(k).get_tensor()) for k in names}
    np.savez(root / f"{task}.params.npz", **values)


def rec_weights(root, graph, source):
    # Follow each upstream Conv through consecutive BatchNorm or MobileOne scaling.
    ops = json.loads((root / "rec.ops.json").read_text(encoding="utf-8"))
    conv = [node for node in graph.node if node.op_type == "Conv"]
    positions = [i for i, op in enumerate(ops) if op["type"] in ("conv2d", "depthwise_conv2d")]
    weights = {}
    used = set()

    def read(name):
        used.add(name)
        return source[name]

    for node, i in zip(conv, positions, strict=True):
        op = ops[i]
        if node.output[0] != op["outputs"]["Output"][0]:
            raise ValueError("Convolution order differs from the audited export")
        name = op["inputs"]["Filter"][0]
        if name == node.input[1]:
            continue
        after = ops[i+1]
        if after["type"] == "batch_norm":
            bn = after["inputs"]
            gain = read(bn["Scale"][0]) / np.sqrt(read(bn["Variance"][0]) + after["eps"])
            bias = read(bn["Bias"][0]) - read(bn["Mean"][0]) * gain
        elif after["type"] == "elementwise_add" and ops[i+2]["type"] == "elementwise_mul":
            scale = ops[i+2]["inputs"]
            key, = set(scale["X"] + scale["Y"]) & source.keys()
            gain = read(key).reshape(-1)
            bias = read(after["inputs"]["Y"][0]) * gain
        else:
            raise ValueError(f"Unexpected folding pattern at {name}")
        weights[node.input[1]] = read(name) * gain.reshape(-1, 1, 1, 1)
        weights[node.input[2]] = bias

    for name in source.keys() - used:
        weights[name] = source[name]
    return weights


def audit(root, path, task):
    import onnx

    graph = onnx.load(path).graph
    source = dict(np.load(root / f"{task}.params.npz", allow_pickle=False))
    values = {x.name: onnx.numpy_helper.to_array(x) for x in graph.initializer}
    if task == "rec":
        expected = rec_weights(root, graph, source)
    else:
        # Match the multiset of raw values, including renamed and reshaped biases.
        # Three parameters have subnormal values flushed to 0 by the ONNX exporter.
        expected = {}
        for name, x in source.items():
            def matches(y):
                if y.size != x.size or y.dtype != x.dtype:
                    return False
                flat = x.ravel()
                return np.all((flat == y.ravel()) |
                              ((np.abs(flat) < np.finfo(np.float32).tiny) & (y.ravel() == 0)))
            key, = [k for k, y in values.items() if k not in expected and matches(y)]
            expected[key] = x

    rows = []
    for key, x in sorted(expected.items()):
        y = values[key]
        if x.size != y.size or x.dtype != y.dtype:
            raise ValueError(f"Layout mismatch at {key}")
        x = np.ascontiguousarray(x.ravel())
        y = np.ascontiguousarray(y.ravel())
        rows.append(dict(name=key, source_sha256=hashlib.sha256(x).hexdigest(),
                         onnx_sha256=hashlib.sha256(y).hexdigest(), count=x.size,
                         changed=int((x != y).sum()), max_abs=float(np.max(np.abs(x-y)))))
    helpers = sorted(values.keys() - expected.keys())
    if any("helper.constant." not in name and values[name].dtype != np.int64 for name in helpers):
        raise ValueError(f"Unmatched parameters: {helpers}")
    report = dict(task=task, model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  paddle_tensors=len(source), compared=len(expected), helpers=helpers,
                  bitwise_equal=sum(row["source_sha256"] == row["onnx_sha256"] for row in rows),
                  changed=sum(row["changed"] for row in rows), max_abs=max(row["max_abs"] for row in rows))
    print(json.dumps(report))
    (root / f"{task}.audit.json").write_text(json.dumps(dict(**report, rows=rows), indent=2), encoding="utf-8")
    if report["max_abs"] >= np.finfo(np.float32).tiny:
        raise ValueError("Found a normal-range parameter difference")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("rec", "det"))
    p.add_argument("--root", type=Path, default=Path("artifacts/ocr-cpu/reference"))
    p.add_argument("--onnx", type=Path, help="Omit in Paddle environment to export parameters")
    args = p.parse_args()
    if args.onnx:
        audit(args.root, args.onnx, args.task)
    else:
        extract(args.root, args.task)
