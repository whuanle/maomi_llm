"""Deterministic offline F32 export. Original F16/Q8 files are never rewritten."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--research-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--canonical-f16", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--gguf-module-dir", type=Path)
    a = p.parse_args()
    # Check byte identity before importing deserializers or opening output.
    inputs = {"checkpoint": (a.model_dir / "pytorch_model.bin", "69a1d6ec829cee349360b3b677ac0aa99a7d88822d1a6578370029efffdca3f5"),
              "canonicalF16": (a.canonical_f16, "a341c486ce21b26f81f62b5ec3223d00132ad08342e3119c6e6befb8ad335fbd"),
              "config": (a.model_dir / "config.json", "bcae8ed74fed77fb51c58462b62397fee6b1a1a34aece79183a0dd02ad329e71"),
              "parameters": (a.research_dir / "parameters.json", "965d58ad28d4bab2c3757c1c9671e46c4eb09a806d388ac921acab5c4eecf511")}
    for name, (path, expected) in inputs.items():
        if sha(path) != expected:
            raise ValueError(f"Pinned {name} hash mismatch: {path}")
    if a.output.exists() or a.manifest.exists():
        raise ValueError("Output/manifest already exist; choose new paths")
    if a.gguf_module_dir:
        sys.path.insert(0, str(a.gguf_module_dir.resolve()))
    import gguf
    import numpy as np
    import torch
    from importlib.metadata import version
    if version("gguf") != "0.19.0":
        raise ValueError("Expected gguf 0.19.0")
    reference = gguf.GGUFReader(str(a.canonical_f16))
    if len(reference.tensors) != 269:
        raise ValueError("Expected 269 canonical tensors")
    state = torch.load(a.model_dir / "pytorch_model.bin", weights_only=True, map_location="cpu")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(a.output), "maomimarian")
    for key, field in reference.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        value = "F32" if key == "maomi.marian.precision" else field.contents()
        if field.types == [gguf.GGUFValueType.STRING]:
            writer.add_string(key, value)
        elif field.types == [gguf.GGUFValueType.UINT32]:
            writer.add_uint32(key, value)
        else:
            raise ValueError(f"Unexpected metadata type: {key}")
    tensors = []
    for tensor in reference.tensors:
        if tensor.name.startswith("tokenizer.") or "embed_positions" in tensor.name:
            array = tensor.data.copy()
            storage = tensor.tensor_type
        else:
            if tensor.name not in state:
                raise ValueError(f"Missing learned tensor: {tensor.name}")
            array = state[tensor.name].detach().float().numpy().astype("<f4")
            storage = gguf.GGMLQuantizationType.F32
            if list(array.shape)[::-1] != [int(n) for n in tensor.shape] or not np.isfinite(array).all():
                raise ValueError(f"Invalid source tensor: {tensor.name}")
        writer.add_tensor(tensor.name, array, raw_dtype=storage)
        tensors.append({"name": tensor.name, "shape": list(array.shape), "storage": storage.name, "bytes": array.nbytes})
    writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file(); writer.close()
    record = {"architecture": "maomimarian", "precision": "F32", "file": str(a.output.resolve()), "bytes": a.output.stat().st_size, "sha256": sha(a.output),
              "inputs": {name: {"file": str(path.resolve()), "sha256": expected} for name, (path, expected) in inputs.items()},
              "positionProvenance": "Bitwise F32 positional tables from pinned complete F16 GGUF, never libm regeneration",
              "torch": torch.__version__, "numpy": np.__version__, "gguf": version("gguf"), "tensors": tensors}
    a.manifest.parent.mkdir(parents=True, exist_ok=True)
    a.manifest.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(record["bytes"], record["sha256"])


if __name__ == "__main__":
    main()
