from pathlib import Path
import json
import hashlib
import collections
import struct
import argparse
import onnx
import onnxsim
import numpy as np
from onnx import helper as oh, numpy_helper as nh


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce the pinned PP-OCRv6 Tiny recognition profile from SimdPaddleOCR."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Directory containing rec.onnx and ppocr_keys.txt",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New destination directory"
    )
    parser.add_argument(
        "--reference-pins",
        type=Path,
        help="Optional existing Paddle CTC pins.json supplying twelve shared input fixtures for ORT validation",
    )
    args = parser.parse_args()
    src = args.source
    out = args.output
    source = (src / "rec.onnx").read_bytes()

    def sha(x):
        return hashlib.sha256(x).hexdigest()

    if (
        sha(source)
        != "9ef676d6ed3c88256a2d92c640c44f25b0c40947e111b14b8be8f594091563e6"
    ):
        raise ValueError("Expected rec.onnx from SimdPaddleOCR revision 6c879aad")
    profile = "maomi.ppocrv6.tiny.rec.bench.f32.v1"
    arch = "maomippocrv6"
    manifest = {"revision": "6c879aad45de8fcf870a65c9531d3bc7da72fb77"}
    chars = (
        ["blank"]
        + (src / "ppocr_keys.txt")
        .read_text(encoding="utf-8-sig")
        .rstrip("\n")
        .split("\n")
        + [" "]
    )

    canonical = b"".join(struct.pack("<I", len(c.encode())) + c.encode() for c in chars)
    if (
        len(chars) != 6906
        or sha(canonical)
        != "68efed1f8b99f3b19f78423f28a5ae10e5ad4607f9fb11565af2b2cf82a56059"
    ):
        raise ValueError("Unexpected CTC dictionary")
    out.mkdir(parents=True, exist_ok=False)
    m = onnx.load_from_string(source)
    input_name = m.graph.input[0].name
    simplified, check = onnxsim.simplify(
        m, overwrite_input_shapes={input_name: [1, 3, 48, 320]}, check_n=0
    )
    if not check:
        raise ValueError("Simplification failed")
    g = simplified.graph

    def shape(x):
        return [d.dim_value for d in x.type.tensor_type.shape.dim]

    dims = {
        x.name: shape(x) for x in list(g.value_info) + list(g.input) + list(g.output)
    }
    init = {x.name: nh.to_array(x) for x in g.initializer}
    nodes = []
    for i, n in enumerate(g.node):
        key = "bench_" + str(i)
        if n.op_type == "BatchNormalization":
            gamma, beta, mean, var = [init[x] for x in n.input[1:]]
            eps = next(a.f for a in n.attribute if a.name == "epsilon")
            a = gamma / np.sqrt(var + eps)
            b = beta - mean * a
            if len(dims[n.input[0]]) != 3:
                raise ValueError("BatchNormalization rank")
            init[key + "a"] = a.reshape(1, -1, 1)
            init[key + "b"] = b.reshape(1, -1, 1)
            nodes.extend(
                [
                    oh.make_node(
                        "Mul", [n.input[0], key + "a"], [key + "x"], name=key + "mul"
                    ),
                    oh.make_node(
                        "Add", [key + "x", key + "b"], [n.output[0]], name=key + "add"
                    ),
                ]
            )
        elif n.op_type == "Unsqueeze":
            init[key + "shape"] = np.array(dims[n.output[0]], np.int64)
            nodes.append(
                oh.make_node(
                    "Reshape",
                    [n.input[0], key + "shape"],
                    [n.output[0]],
                    name=key + "reshape",
                )
            )
        else:
            nodes.append(n)
    used = set(x for n in nodes for x in n.input)
    del g.node[:]
    g.node.extend(nodes)
    del g.initializer[:]
    g.initializer.extend(nh.from_array(v, k) for k, v in init.items() if k in used)
    for i, n in enumerate(g.node):
        n.name = f"{n.op_type}_{i}"
        if n.op_type == "ReduceMean":
            for attr in list(n.attribute):
                if attr.name == "keepdims":
                    if attr.i != 1:
                        raise ValueError("ReduceMean must retain dimensions")
                    n.attribute.remove(attr)
    simplified = onnx.shape_inference.infer_shapes(simplified, data_prop=True)
    onnx.checker.check_model(simplified)
    static = out / "v6-static.onnx"
    onnx.save(simplified, static)

    def save_json(p, x):
        p.write_bytes(json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode())

    def export():
        inferred = onnx.shape_inference.infer_shapes(simplified)
        dims = {
            x.name: shape(x)
            for x in list(inferred.graph.value_info)
            + list(inferred.graph.input)
            + list(inferred.graph.output)
        }
        if any(
            any(not isinstance(d, int) or d <= 0 for d in ds) for ds in dims.values()
        ):
            raise ValueError("unresolved/nonpositive frozen activation dimensions")
        constants = {
            x.name: onnx.numpy_helper.to_array(x) for x in simplified.graph.initializer
        }

        def attr(a):
            v = onnx.helper.get_attribute_value(a)
            return v.decode("utf8") if isinstance(v, bytes) else v

        plan = {
            "profile": profile,
            "source_sha256": sha(source),
            "static_sha256": sha(static.read_bytes()),
            "source_revision": manifest["revision"],
            "input_shape": [1, 3, 48, 320],
            "output": [simplified.graph.output[0].name],
            "opset": [
                {"domain": o.domain, "version": o.version}
                for o in simplified.opset_import
            ],
            "dimensions": dims,
            "operators": dict(
                collections.Counter(n.op_type for n in simplified.graph.node)
            ),
            "constants": {
                k: {
                    "dtype": str(v.dtype),
                    "shape": list(v.shape),
                    "sha256": sha(v.tobytes()),
                    **({"values": v.tolist()} if v.size <= 32 else {}),
                }
                for k, v in constants.items()
            },
            "nodes": [
                {
                    "index": i,
                    "name": n.name,
                    "op": n.op_type,
                    "inputs": list(n.input),
                    "outputs": list(n.output),
                    "output_shapes": [dims.get(o) for o in n.output],
                    "attrs": {a.name: attr(a) for a in n.attribute},
                }
                for i, n in enumerate(simplified.graph.node)
            ],
        }
        save_json(out / "static-plan.json", plan)
        import gguf

        dest = out / "model-f32.gguf"
        writer = gguf.GGUFWriter(str(dest) + ".part", arch)
        writer.add_name(profile)
        writer.add_string("maomi.profile", profile)
        writer.add_string("maomi.source_sha256", plan["static_sha256"])
        writer.add_string("general.license", "apache-2.0")
        plan_bytes = (out / "static-plan.json").read_bytes()
        writer.add_string("maomi.execution_plan", plan_bytes.decode("utf8"))
        writer.add_string("maomi.execution_plan_sha256", sha(plan_bytes))
        writer.add_uint32("maomi.execution_plan_bytes", len(plan_bytes))
        writer.add_array("maomi.ctc_characters", chars)
        writer.add_string("maomi.ctc_characters_sha256", sha(canonical))
        maps = {}
        integers = {}
        physical = 0
        for i, (name, value) in enumerate(constants.items()):
            original_shape = list(value.shape)
            if np.issubdtype(value.dtype, np.integer):
                integers[name] = {
                    "logical_shape": original_shape,
                    "dtype": str(value.dtype),
                    "values": value.tolist(),
                }
                maps[name] = {
                    "integer_metadata": name,
                    "logical_shape": original_shape,
                    "source_dtype": str(value.dtype),
                }
                continue
            tensor = "t" + str(i)
            writer.add_tensor(
                tensor,
                np.ascontiguousarray(
                    np.asarray(value, dtype=np.float32).reshape(value.shape or (1,))
                ),
            )
            maps[name] = {
                "tensor": tensor,
                "logical_shape": original_shape,
                "source_dtype": str(value.dtype),
            }
            physical += 1
        map_json = json.dumps(maps, separators=(",", ":"))
        writer.add_string("maomi.tensor_map", map_json)
        writer.add_string("maomi.tensor_map_sha256", sha(map_json.encode("utf8")))
        writer.add_string(
            "maomi.integer_constants", json.dumps(integers, separators=(",", ":"))
        )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        part = Path(str(dest) + ".part")
        if (
            sha(part.read_bytes())
            != "b6e3f78219bc2c20b4038542b2b43411038fb990f3d0d3f26a3d214d4ab9a055"
        ):
            raise ValueError(
                "Frozen export drift. Check tool versions before using this model."
            )
        part.rename(dest)
        outname = simplified.graph.output[0].name
        pins = [
            arch,
            profile,
            sha(plan_bytes),
            len(plan_bytes),
            plan["static_sha256"],
            sha(map_json.encode()),
            sha(canonical),
            len(chars),
            physical,
            len(nodes),
            11,
            input_name,
            outname,
        ]
        if dims[outname] != [1, 40, 6906]:
            raise ValueError("CTC shape")
        print(pins)
        print("original", sha(source), "gguf", sha(dest.read_bytes()))
        save_json(out / "profile-pins.json", pins)

    export()
    (out / "original.onnx").write_bytes(source)
    if args.reference_pins:
        # Import only for independent verification. No ORT or ONNX libraries are used by the C# runtime.
        import onnxruntime as ort

        model = out / "model-f32.gguf"
        original = ort.InferenceSession(source, providers=["CPUExecutionProvider"])
        fixtures = json.loads(args.reference_pins.read_bytes())
        cases = json.loads(Path(fixtures["oraclePath"]).read_bytes())["cases"]
        expected = []
        for index, item in enumerate(cases):
            data = Path(item["input"]["path"]).read_bytes()
            if sha(data) != item["input"]["sha256"]:
                raise ValueError("Input tensor drift")
            y = original.run(
                None,
                {input_name: np.frombuffer(data, dtype="<f4").reshape(1, 3, 48, 320)},
            )[0]
            if y.shape != (1, 40, 6906) or not np.isfinite(y).all():
                raise ValueError("Unexpected reference probabilities")
            target = out / f"{index}.probabilities.f32"
            target.write_bytes(y.astype("<f4").tobytes())
            ids = y[0].argmax(axis=1).tolist()
            keep = [t for t, i in enumerate(ids) if i and (t == 0 or ids[t - 1] != i)]
            scores = [float(y[0, t, ids[t]]) for t in keep]
            text = "".join(chars[ids[t]] for t in keep)
            row = {
                k: item[k]
                for k in (
                    "key",
                    "input",
                    "format",
                    "width",
                    "height",
                    "stride",
                    "truth",
                    "rawPath",
                    "rawSha256",
                )
            }
            row.update(
                text=text,
                decoded=dict(
                    text=text,
                    character_ids=[ids[t] for t in keep],
                    selected_probabilities=scores,
                    confidence=sum(scores) / len(scores) if scores else 0,
                ),
                probabilities=dict(
                    path=str(target.resolve()),
                    sha256=sha(target.read_bytes()),
                    bytes=target.stat().st_size,
                ),
            )
            expected.append(row)
        oracle = out / "oracle.json"
        save_json(oracle, dict(cases=expected))
        save_json(
            out / "pins.json",
            dict(
                profile=profile,
                architecture=arch,
                modelPath=str(model.resolve()),
                modelSha256=sha(model.read_bytes()),
                modelBytes=model.stat().st_size,
                nodeCount=len(nodes),
                oraclePath=str(oracle.resolve()),
            ),
        )


if __name__ == "__main__":
    main()
