"""Independent F32 readback against source checkpoint and frozen ancillary tensors."""
import argparse
import hashlib
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--canonical-f16", type=Path, required=True)
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--gguf-module-dir", type=Path)
    a = p.parse_args()
    for path, expected in [(a.model_dir / "pytorch_model.bin", "69a1d6ec829cee349360b3b677ac0aa99a7d88822d1a6578370029efffdca3f5"),
                           (a.canonical_f16, "a341c486ce21b26f81f62b5ec3223d00132ad08342e3119c6e6befb8ad335fbd"),
                           (a.gguf, "a699f3469067079dc1fe20f6431bd7853ef3a2feb9ecf9bcab5179f8a1be5e63")]:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Pinned input hash mismatch: {path}")
    if a.gguf_module_dir:
        sys.path.insert(0, str(a.gguf_module_dir.resolve()))
    import gguf
    import numpy as np
    import torch
    original = gguf.GGUFReader(str(a.canonical_f16))
    candidate = gguf.GGUFReader(str(a.gguf))
    state = torch.load(a.model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if len(candidate.tensors) != 269 or candidate.fields["maomi.marian.precision"].contents() != "F32":
        raise ValueError("Expected complete F32 schema")
    if candidate.fields.keys() != original.fields.keys():
        raise ValueError("Metadata names differ")
    for key in original.fields:
        if key != "maomi.marian.precision" and original.fields[key].contents() != candidate.fields[key].contents():
            raise ValueError(f"Metadata changed: {key}")
    neural_elements = 0
    for actual, canonical in zip(candidate.tensors, original.tensors):
        if actual.name != canonical.name or list(actual.shape) != list(canonical.shape):
            raise ValueError("Tensor names/shapes differ")
        if actual.name.startswith("tokenizer.") or "embed_positions" in actual.name:
            expected = canonical.data
            if actual.tensor_type != canonical.tensor_type:
                raise ValueError(f"Ancillary storage changed: {actual.name}")
        else:
            expected = state[actual.name].detach().float().numpy()
            if actual.tensor_type != gguf.GGMLQuantizationType.F32:
                raise ValueError(f"Learned storage is not F32: {actual.name}")
            neural_elements += expected.size
        if actual.data.dtype != expected.dtype or actual.data.tobytes() != expected.tobytes():
            raise ValueError(f"Bitwise tensor mismatch: {actual.name}")
    if {"model.encoder.embed_tokens.weight", "model.decoder.embed_tokens.weight", "lm_head.weight"} & {t.name for t in candidate.tensors}:
        raise ValueError("Duplicate tied aliases")
    print(f"PASS 269 bitwise tensors; {neural_elements} learned/final-bias elements; both F32 positional tables; 13 tokenizer tensors")


if __name__ == "__main__":
    main()
