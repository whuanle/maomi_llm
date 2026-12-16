"""Regenerate weight-free Small/Medium graph resources from the catalog-pinned ONNX profiles.
Developer dependencies: onnx, PyYAML. Pass the catalog download root containing model ID folders.
"""
import hashlib
import json
import sys
from pathlib import Path

import onnx
import yaml

ROOT = Path(__file__).resolve().parents[2] / "src"
DEST = ROOT / "Maomi.LLM.Runtime.Ocr.PpOcrV6"


def backbone(size):
    for name in ("stem1", "stem2a", "stem2b", "stem3", "stem4"):
        yield f"rec.bb.stem.{name}.conv"
    for stage, depth in enumerate([1, 2 if size == "small" else 3, 7, 3]):
        for block in range(depth):
            prefix = f"rec.bb.blk.{stage}.b.{block}"
            yield prefix + ".dw"
            if (stage, block) in {(0, 0), (1, 2), (2, 1), (2, 3), (2, 5), (3, 1)}:
                yield prefix + ".se1"
                yield prefix + ".se2"
            yield prefix + ".cm1"
            yield prefix + ".cm2"


def slots(size):
    yield from backbone(size)
    for index in range(3):
        yield f"rec.head.encoder.conv_block.{index}.conv"
    for index in range(2):
        for name in ("layer_norm1", "self_attn.qkv", "self_attn.projection", "layer_norm2", "mlp.fc1", "mlp.fc2"):
            yield f"rec.head.encoder.svtr_block.{index}.{name}"
    yield "rec.head.encoder.norm"
    yield "rec.head.head"


def generate(path, size, sha):
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha
    model = onnx.load_from_string(data)
    g = model.graph
    # Source GGUF has the three head batch norms folded into convolutions.
    # Safetensors is folded by the C# loader. Retain a per-channel bias Add.
    initializers = {t.name: t for t in g.initializer}
    remove = set()
    for node in g.node:
        if node.op_type != "BatchNormalization":
            continue
        bias = initializers[node.input[2]]
        bias.dims[:] = [1, bias.dims[0], 1, 1]
        remove.update([node.input[1], *node.input[3:]])
        node.op_type = "Add"
        node.input[:] = [node.input[0], bias.name]
        del node.attribute[:]
    for name in remove:
        g.initializer.remove(initializers[name])
    params = [t for t in g.initializer if t.data_type == onnx.TensorProto.FLOAT and t.dims and max(t.dims) > 5]
    rename = {}
    for tensor, (prefix, suffix) in zip(params, ((k, s) for k in slots(size) for s in ("weight", "bias")), strict=True):
        name = prefix + "." + suffix
        if tensor.name.startswith("linear_") and suffix == "weight":
            name = "transpose:" + name
        rename[tensor.name] = name
        tensor.name = name
        tensor.ClearField("raw_data")
        tensor.ClearField("float_data")
    for node in g.node:
        node.input[:] = [rename.get(k, k) for k in node.input]
    del g.value_info[:]
    (DEST / f"{size}.graph").write_bytes(model.SerializeToString())


if __name__ == "__main__":
    sources = Path(sys.argv[1])
    entries = json.loads((ROOT / "Maomi.LLM.Models/catalog.json").read_bytes())
    for size in ("small", "medium"):
        mid = f"pp-ocrv6-{size}-rec-onnx"
        entry = next(e for e in entries if e["id"] == mid)
        generate(sources / mid / entry["entry"], size, entry["files"][0]["sha256"])
    # Use the inference.yml from the same official Small revision for the shared alphabet.
    config = yaml.safe_load((sources / "pp-ocrv6-small-rec-onnx/inference.yml").read_bytes())
    labels = [""] + config["PostProcess"]["character_dict"] + [" "]
    assert len(labels) == 18710
    (DEST / "svtr-characters.json").write_bytes(json.dumps(labels, ensure_ascii=False, separators=(",", ":")).encode())
