"""Export deterministic native-layout Safetensors, comparing every tensor to its pinned source."""
import argparse
import hashlib
import json
import struct

from common import (ASSETS, LOCK, PROFILES, REF, check, checked_source, digest, encode_json, fix_cpu, load_model,
                    publish_temp, specials, staging_path, tokenizer_pair, write_json)
from safetensors import safe_open
from safetensors.torch import load_file
import torch

SHARED = "model.shared.weight"
ALIASES = ["model.encoder.embed_tokens.weight", "model.decoder.embed_tokens.weight", "lm_head.weight"]


def raw_bytes(tensor):
    return memoryview(tensor.detach().contiguous().cpu().numpy()).cast("B")


def byte_tensor(value):
    return torch.frombuffer(bytearray(value), dtype=torch.int8)


def write_verified(path, tensors):
    # Safetensors header has one deterministic order. Place all F32 first, so every
    # floating tensor is four-byte aligned regardless of the embedded JSON length.
    order = sorted(tensors, key=lambda k: (tensors[k].dtype == torch.int8, k))
    header, records, offset = {}, {}, 0
    for name in order:
        tensor = tensors[name]
        dtype = {torch.float32: "F32", torch.int8: "I8"}[tensor.dtype]
        data = raw_bytes(tensor)
        header[name] = dict(shape=list(tensor.shape), dtype=dtype, data_offsets=[offset, offset + len(data)])
        records[name] = dict(shape=list(tensor.shape), dtype=dtype, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        offset += len(data)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("ascii")
    header_bytes += b" " * (-len(header_bytes) % 8)
    with staging_path(path) as temporary:
        with temporary.open("xb") as stream:
            stream.write(struct.pack("<Q", len(header_bytes)))
            stream.write(header_bytes)
            for name in order:
                stream.write(raw_bytes(tensors[name]))
        with safe_open(str(temporary), framework="pt", device="cpu") as loaded:
            check(set(loaded.keys()) == set(tensors), "Round-trip tensor set differs")
            for name in order:
                actual = loaded.get_tensor(name)
                check(torch.equal(actual, tensors[name]) and actual.dtype == tensors[name].dtype and
                      hashlib.sha256(raw_bytes(actual)).hexdigest() == records[name]["sha256"], f"Round-trip mismatch: {name}")
                del actual
        publish_temp(path, temporary)
    return records


@torch.inference_mode()
def export_profile(profile, directory, lock):
    out = ASSETS / profile / "maomi-m2m100-f32"
    source = directory / lock["weightFile"]
    files = {r["file"]: r["sha256"] for r in lock["files"]}
    if source.suffix == ".bin":
        state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    else:
        state = load_file(str(source), device="cpu")
    model = load_model(directory)
    instantiated = model.state_dict()
    check(set(state) - set(ALIASES) == set(instantiated) - set(ALIASES), "Source and model bindings differ")
    shared_hash = hashlib.sha256(raw_bytes(state[SHARED])).hexdigest()
    aliases = {}
    for name in ALIASES:
        raw = state.get(name)
        if raw is not None:
            check(raw.dtype == state[SHARED].dtype and torch.equal(raw, state[SHARED]) and
                  hashlib.sha256(raw_bytes(raw)).hexdigest() == shared_hash, f"Original alias differs: {name}")
        check(instantiated[name].data_ptr() == instantiated[SHARED].data_ptr(), f"Model alias is not tied: {name}")
        check(torch.equal(instantiated[name], state[SHARED]), f"Model shared parameter differs from source: {name}")
        aliases[name] = {"source_key_present": raw is not None, "instantiated_storage_tied_to": SHARED,
                         "instantiated_values_match_original_shared": True, "shared_sha256": shared_hash}
    tensors = {k: v for k, v in state.items() if k not in ALIASES}
    for name, value in tensors.items():
        check(value.dtype == torch.float32 and torch.equal(instantiated[name], value), f"Binding differs: {name}")
    unique_parameters = sum(t.numel() for t in tensors.values())
    check(unique_parameters == sum(t.numel() for t in model.parameters()), "Unique parameter count differs")
    positions = model.model.encoder.embed_positions.weights
    check(tuple(positions.shape) == (1026, 1024) and positions.dtype == torch.float32 and
          torch.equal(positions, model.model.decoder.embed_positions.weights), "Unexpected position table")
    tok, _ = tokenizer_pair(profile, directory)
    definition = specials(profile, tok)
    tensors.update({"maomi.position_embeddings": positions,
                    "maomi.tokenizer.spm": byte_tensor((directory / "sentencepiece.bpe.model").read_bytes()),
                    "maomi.tokenizer.vocab_json": byte_tensor((directory / "vocab.json").read_bytes()),
                    "maomi.tokenizer.specials_json": byte_tensor(encode_json(definition))})
    target = out / "model.safetensors"
    records = write_verified(target, tensors)
    config = json.loads((directory / "config.json").read_text("utf8"))
    config["maomi_m2m100_profile"] = {
        "version": 1, "id": profile, "precision": "F32", "source_repo": lock["repo"],
        "source_revision": lock["revision"], "source_sha256": files[lock["weightFile"]],
    }
    write_json(out / "config.json", config)
    manifest = {"profile": config["maomi_m2m100_profile"], "sources": files, "source_lock_sha256": digest(LOCK),
        "export_file": target.name, "export_bytes": target.stat().st_size, "export_sha256": digest(target),
        "config_sha256": digest(out / "config.json"), "tensor_count": len(tensors),
        "source_state_dict_numel_with_stored_aliases": sum(v.numel() for v in state.values()),
        "source_weight_storage_unique_numel": sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() // t.element_size()
                                                   for t in state.values()}.values()),
        "source_unique_model_parameters": unique_parameters, "source_weight_key_count": len(state),
        "source_instantiated_state_dict_numel": sum(x.numel() for x in instantiated.values()),
        "aliases": aliases, "position_source": "Original HF model.model.encoder.embed_positions.weights (nonpersistent buffer), bit-equal decoder table.",
        "layout": "Safetensors shapes in original HF order; little-endian C-order tensor bytes.",
        "roundtrip": "Every exported name, shape, dtype and content checked using safetensors.safe_open; each neural tensor is byte-identical to its pinned original.",
        "tensors": records}
    write_json(out / "export-manifest.json", manifest)
    write_json(REF / profile / "export-manifest.json", manifest)
    write_json(REF / profile / "specials.json", definition)
    print(profile, len(tensors), unique_parameters, target.stat().st_size, manifest["export_sha256"], flush=True)


def run(profile):
    with checked_source(profile) as (directory, lock):
        export_profile(profile, directory, lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    fix_cpu()
    run(parser.parse_args().profile)
