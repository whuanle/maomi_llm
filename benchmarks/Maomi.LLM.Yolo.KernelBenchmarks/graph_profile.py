"""Inspect the exact FP32 ONNX template, its logical tensors and fused layer timings."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import struct

import numpy as np
import onnx
import onnxruntime as ort


def fingerprint(graph):
    data = graph.SerializeToString()
    digest = hashlib.sha256()
    position = 0
    for weight in graph.initializer:
        if not weight.name.endswith((".weight", ".bias")) or weight.name == "model.22.dfl.conv.weight":
            continue
        raw = weight.SerializeToString()
        start = data.index(raw, position) + raw.index(weight.raw_data)
        digest.update(struct.pack("<ii", start, len(weight.raw_data)))
        digest.update(data[position:start])
        position = start + len(weight.raw_data)
    digest.update(data[position:])
    return digest.hexdigest()


def inspect_graph(model_path, root, direct=False):
    model = onnx.load(model_path)
    graph = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    initial = {t.name: t for t in graph.initializer}
    dims = {t.name: tuple(t.dims) for t in graph.initializer}
    sizes = {t.name: len(t.raw_data) for t in graph.initializer}
    for value in (*graph.input, *graph.value_info, *graph.output):
        tensor = value.type.tensor_type
        dims[value.name] = tuple(d.dim_value for d in tensor.shape.dim)
        sizes[value.name] = math.prod(dims[value.name]) * np.dtype(
            onnx.helper.tensor_dtype_to_np_dtype(tensor.elem_type)).itemsize

    counts = Counter(node.op_type for node in graph.node)
    stats = dict(model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                 graph_sha256_excluding_trainable_payloads=fingerprint(model.graph),
                 graph_bytes=model.graph.ByteSize(), nodes=len(graph.node), operators=counts,
                 onnx=onnx.__version__, numpy=np.__version__, onnxruntime=ort.__version__,
                 initializers=len(initial), initializer_bytes=sum(len(t.raw_data) for t in initial.values()),
                 conv_macs=0, conv_parameters=0, learned_bytes=0, expanded_bytes=0,
                 logical_reads=0, logical_writes=0)
    rows = []
    for index, node in enumerate(graph.node):
        inputs = [x for x in node.input if x]
        read = sum(sizes[x] for x in inputs)
        write = sum(sizes[x] for x in node.output)
        stats["logical_reads"] += read
        stats["logical_writes"] += write
        weights = [x for x in inputs if x in initial]
        weight_bytes = sum(sizes[x] for x in weights)
        parameters = macs = expansion = 0
        kernel = ""
        group = ""
        if node.op_type == "Conv":
            name = node.input[1]
            group = name.removeprefix("model.").removesuffix(".weight").removesuffix(".conv")
            out_channels, in_channels, height, width = dims[name]
            attributes = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            macs = math.prod(dims[node.output[0]]) * in_channels * height * width
            parameters = sum(math.prod(dims[x]) for x in weights)
            stats["conv_macs"] += macs
            stats["conv_parameters"] += parameters
            if group == "22.dfl":
                kernel = "DFL"
                group = "22.decode0/1/2"
            else:
                stats["learned_bytes"] += weight_bytes
                kernel = f"{width}x{height}/s{attributes['strides'][0]}"
                if not direct and width == height == 3 and attributes["strides"] == [1, 1] and in_channels >= 32:
                    expansion = 7 * 4 * in_channels * out_channels
                    stats["expanded_bytes"] += expansion
                    kernel = "Winograd F(2,3)"
        rows.append(dict(index=index, op=node.op_type, name=node.name, execution_group=group, kernel=kernel,
                         input_shapes=json.dumps([dims[x] for x in inputs]),
                         output_shapes=json.dumps([dims[x] for x in node.output]),
                         conv_macs=macs, conv_flops=2 * macs, conv_parameters=parameters,
                         initializer_bytes=weight_bytes, extra_packed_bytes=expansion,
                         logical_read_bytes=read, logical_write_bytes=write))
    stats["conv_flops"] = 2 * stats["conv_macs"]
    stats["packed_bytes"] = stats["learned_bytes"] + stats["expanded_bytes"]
    write_csv(root / "nodes.csv", rows)
    return stats


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def profile(root):
    with (root / "layers.csv").open(encoding="utf-8") as source:
        reader = csv.DictReader(source)
        groups = defaultdict(list)
        for row in reader:
            groups[row["name"]].append(row)
    summary = []
    for name, samples in groups.items():
        row = {"name": name, "samples": len(samples)}
        for column in ("wall_ms", "worker_ms", "thread_cycles", "thread_cpu_ns"):
            if column in samples[0]:
                row[column] = median(float(item[column]) for item in samples)
        if "worker_ms" in row:
            row["active_workers"] = median(float(x["worker_ms"]) / float(x["wall_ms"]) for x in samples)
        summary.append(row)
    summary.sort(key=lambda row: -row["wall_ms"])
    write_csv(root / "fused.csv", summary)


def compare(model_path, root, paths):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
    rows = []
    for index, path in enumerate(paths):
        source = np.fromfile(path, "<f4").reshape(1, 3, 640, 640)
        reference = session.run(None, {"images": source})[0].reshape(84, 8400)
        result = np.fromfile(root / f"{index}.f32le.bin", "<f4").reshape(84, 8400)
        error = np.abs(result - reference)
        if not np.isfinite(error).all():
            raise ValueError(f"Nonfinite result for {path}")
        rows.append(dict(index=index, input=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         box_max=float(error[:4].max()), box_mean=float(error[:4].mean()),
                         score_max=float(error[4:].max()), score_mean=float(error[4:].mean()),
                         coords_over_1e_3=int((error[:4] > .001).sum()),
                         crosses_025=int(np.count_nonzero((result[4:] >= .25) != (reference[4:] >= .25)))))
    write_csv(root / "parity.csv", rows)


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("model", type=Path)
    arguments.add_argument("output", type=Path)
    arguments.add_argument("inputs", type=Path, nargs="*")
    arguments.add_argument("--direct", action="store_true", help="Report the low-memory direct-convolution layout.")
    arguments.add_argument("--generic", action="store_true", help="Compare generic graph outputs without a specialized layout.")
    args = arguments.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.generic:
        if not args.inputs:
            arguments.error("--generic needs at least one input tensor")
        compare(args.model, args.output, args.inputs)
        raise SystemExit(0)
    stats = inspect_graph(args.model, args.output, args.direct)
    (args.output / "graph.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if (args.output / "layers.csv").exists():
        profile(args.output)
    if args.inputs:
        compare(args.model, args.output, args.inputs)
    print(json.dumps(stats, indent=2))
