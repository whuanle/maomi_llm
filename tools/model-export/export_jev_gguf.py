"""Deterministic converter for one pinned llm.asm JEV reference asset only.

No inference, training, quantization or third-party imports. GGUF spec pinned in
the manifest; I8 bit patterns are copied, and the U8 LUT is widened to I32.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

REFERENCE_BYTES = 21280
REFERENCE_SHA256 = "AFA761AC56556F1B3D185417198861FA2DF32CFA1D92EC7594D31B9662440313"
SOURCE_COMMIT = "31ec3af03ce17c3179488357e24adcf0b3db738e"
SOURCE_PATH = "05-ebpf-jev/ml/out/ebpf_jev_model.bin"
GGML_SPEC_COMMIT = "4b326040f9303c302abf1ab9703261be2286b167"
PROFILE = "jev.int8-recurrent.v1"
ALIGNMENT = 32
# GGML ne[0] is contiguous. These are storage dimensions, not matrix notation.
TENSOR_SPECS = (
    ("jev.emb", "I8", 24, (16, 1024), 16, 16384),
    ("jev.w1", "I8", 24, (64, 64), 16400, 4096),
    ("jev.b1", "I32", 26, (64,), 20496, 256),
    ("jev.w2", "I8", 24, (64, 4), 20752, 256),
    ("jev.b2", "I32", 26, (4,), 21008, 16),
    ("jev.sigmoid_lut", "I32", 26, (256,), 21024, 256),
)


def sha256(contents):
    return hashlib.sha256(contents).hexdigest().upper()


def read_reference(path):
    # Never read_bytes() an untrusted source path. Read at most exact-size + 1,
    # including huge/sparse inputs, before allocating anything model-dependent.
    with Path(path).open("rb") as file:
        raw = file.read(REFERENCE_BYTES + 1)
    if len(raw) != REFERENCE_BYTES:
        raise ValueError("reference input must contain exactly 21,280 bytes")
    if struct.unpack_from("<I", raw)[0] != 0x4A455631:
        raise ValueError("invalid little-endian uint32 JEV magic (0x4A455631)")
    for name, offset in (("shift1", 8), ("shift2", 9), ("emb_shift", 12)):
        if raw[offset] > 30:
            raise ValueError(f"{name} shift must be in 0..30")
    if sha256(raw) != REFERENCE_SHA256:
        raise ValueError("SHA-256 differs from the only supported reference input")
    return raw


def _string(value):
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _pad(buffer):
    buffer.extend(bytes((-len(buffer)) % ALIGNMENT))


def build_reference(raw, input_name, output_name):
    """Build both complete outputs in memory from previously validated bytes."""
    metadata = (
        ("general.architecture", 8, "maomijev"),
        ("general.name", 8, "maomi-jev-reference"),
        ("general.alignment", 4, ALIGNMENT),
        ("maomi.profile", 8, PROFILE),
        ("maomi.schema_version", 4, 1),
        ("maomi.reference_revision", 8, "llm.asm:" + SOURCE_COMMIT),
        ("maomi.jev.model_gen", 4, struct.unpack_from("<I", raw, 4)[0]),
        ("maomi.jev.shift1", 4, raw[8]),
        ("maomi.jev.shift2", 4, raw[9]),
        ("maomi.jev.emb_shift", 4, raw[12]),
        ("maomi.jev.thresh_deny", 4, raw[10]),
        ("maomi.jev.max_uncertainty", 4, raw[11]),
    )
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 6, len(metadata)))
    for key, kind, value in metadata:
        header.extend(_string(key))
        header.extend(struct.pack("<I", kind))
        header.extend(_string(value) if kind == 8 else struct.pack("<I", value))
    payload = bytearray()
    tensors = []
    for name, kind, type_id, dimensions, source_offset, source_length in TENSOR_SPECS:
        _pad(payload)
        relative_offset = len(payload)
        source = raw[source_offset:source_offset + source_length]
        values = (b"".join(struct.pack("<i", value) for value in source)
                  if name == "jev.sigmoid_lut" else source)
        payload.extend(values)
        header.extend(_string(name))
        header.extend(struct.pack("<I", len(dimensions)))
        header.extend(struct.pack("<" + "Q" * len(dimensions), *dimensions))
        header.extend(struct.pack("<IQ", type_id, relative_offset))
        tensors.append({"name": name, "type": kind, "type_id": type_id,
                        "dimensions": list(dimensions), "relative_offset": relative_offset,
                        "source_range": {"offset": source_offset, "bytes": source_length},
                        "bytes": len(values),
                        "transform": "U8 to little-endian I32" if name == "jev.sigmoid_lut" else "bitwise copy"})
    _pad(header)
    for tensor in tensors:
        tensor["absolute_offset"] = len(header) + tensor["relative_offset"]
    gguf = bytes(header + payload)
    manifest = {
        "manifest_version": 1,
        "input": {"file": input_name, "bytes": len(raw), "sha256": sha256(raw)},
        "output": {"file": output_name, "bytes": len(gguf), "sha256": sha256(gguf)},
        "source": {"repository": "https://github.com/alesha-pro/llm.asm", "commit": SOURCE_COMMIT,
                   "path": SOURCE_PATH, "reserved_bytes": list(raw[13:16]),
                   "provenance": "SOURCE.md"},
        "licenses": [{"license": "MIT", "file": "llm-asm-LICENSE.txt",
                      "upstream": f"https://github.com/alesha-pro/llm.asm/blob/{SOURCE_COMMIT}/LICENSE"},
                     {"license": "MIT", "file": "../gguf/ggml-LICENSE.txt",
                      "upstream": f"https://github.com/ggml-org/ggml/blob/{GGML_SPEC_COMMIT}/LICENSE"}],
        "ggml_spec_commit": GGML_SPEC_COMMIT,
        "gguf_version": 3, "byte_order": "little", "alignment": ALIGNMENT,
        "architecture": "maomijev", "profile": PROFILE, "schema_version": 1,
        "data_offset": len(header), "weight_bytes": sum(t["bytes"] for t in tensors),
        "metadata": [{"key": key, "type": "STRING" if kind == 8 else "UINT32", "value": value}
                     for key, kind, value in metadata],
        "tensors": tensors,
        "scope": "Only the pinned reference asset; no quality or performance claim.",
    }
    return gguf, (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _distinct_paths(paths):
    resolved = [Path(path).resolve() for path in paths]
    for index, left in enumerate(resolved):
        for right in resolved[index + 1:]:
            if (os.path.normcase(left) == os.path.normcase(right) or
                    (left.exists() and right.exists() and os.path.samefile(left, right))):
                raise ValueError("input, output and manifest must be distinct files")
    return resolved


def stage_file(destination, contents):
    """Write a complete sibling temp; remove only our own temp on failure."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=destination.parent,
                                         prefix=".jev-export-", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            file.write(contents)
            file.flush()
            os.fsync(file.fileno())
        return temporary
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def export_reference(input_path, output_path, manifest_path):
    source, output, manifest = _distinct_paths((input_path, output_path, manifest_path))
    raw = read_reference(source)
    # Both complete, validated representations exist before touching any target.
    gguf, manifest_bytes = build_reference(raw, source.name, output.name)
    staged = []
    gguf_published = False
    try:
        staged.append(stage_file(output, gguf))
        staged.append(stage_file(manifest, manifest_bytes))
        os.replace(staged[0], output)
        gguf_published = True
        os.replace(staged[1], manifest)
    except OSError as error:
        if gguf_published:
            raise OSError("GGUF published; manifest was not published. Two-file replacement is not atomic; "
                          "rerun to repair the pair. " + str(error)) from error
        raise
    finally:
        for temporary in staged:
            temporary.unlink(missing_ok=True)
    return sha256(gguf), len(gguf)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    arguments = parser.parse_args(argv)
    try:
        digest, length = export_reference(arguments.input, arguments.output, arguments.manifest)
    except (OSError, ValueError) as error:
        parser.exit(1, f"export failed: {error}\n")
    print(f"Exported GGUF + manifest: {length} bytes; SHA256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
