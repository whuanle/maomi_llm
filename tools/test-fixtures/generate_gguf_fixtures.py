"""Development-only GGUF test assets. Never imported by the runtime or production exporter.

Run with the isolated reference-tool environment documented in tests/fixtures/gguf/SOURCE.md.
The manual oracle is literal bytes; only the second valid fixture uses the upstream writer.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import struct
import zipfile


MANUAL = bytes.fromhex(
    "47475546"  # 0: GGUF
    "03000000"  # 4: version 3
    "0100000000000000"  # 8: one tensor
    "0100000000000000"  # 16: one metadata entry
    "1400000000000000"  # 24: key length 20
    "67656e6572616c2e617263686974656374757265"  # 32: general.architecture
    "08000000"  # 52: STRING
    "0700000000000000"  # 56: string length 7
    "66697874757265"  # 64: fixture
    "0100000000000000"  # 71: tensor name length 1
    "78"  # 79: x
    "01000000"  # 80: one dimension
    "0400000000000000"  # 84: dimension[0] = 4
    "18000000"  # 92: GGML_TYPE_I8 = 24
    "0000000000000000"  # 96: tensor offset 0
    "0000000000000000"  # 104: padding
    "0000000000000000"  # 112: padding
    "0000000000000000"  # 120: padding
    "807f00ff"  # 128: I8 -128, 127, 0, -1
)
assert len(MANUAL) == 132
ARCHITECTURE = MANUAL[24:71]
TENSOR = MANUAL[71:104]


def u32(value: int) -> bytes:
    return struct.pack("<I", value)


def u64(value: int) -> bytes:
    return struct.pack("<Q", value)


def string(value: str) -> bytes:
    data = value.encode("utf-8")
    return u64(len(data)) + data


def patch(data: bytes, offset: int, value: bytes) -> bytes:
    assert offset + len(value) <= len(data)
    return data[:offset] + value + data[offset + len(value):]


def rebuild(metadata: list[bytes], tensors: list[bytes], payload: bytes = MANUAL[128:], alignment: int = 32) -> bytes:
    """Byte-level splice helper for malformed descendants; no upstream writer/parser."""
    directory = MANUAL[:8] + u64(len(tensors)) + u64(len(metadata)) + b"".join(metadata + tensors)
    return directory + bytes((-len(directory)) % alignment) + payload


def reference_provenance(wheel_directory: Path) -> tuple[list[dict], list[dict]]:
    wheels, dependencies, locks = [], [], []
    for wheel in sorted(wheel_directory.glob("*.whl")):
        digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
        with zipfile.ZipFile(wheel) as archive:
            metadata_file = next(name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))
            metadata = archive.read(metadata_file).decode("utf-8")
        fields = dict(line.split(": ", 1) for line in metadata.splitlines() if line.startswith(("Name: ", "Version: ")))
        name, version = fields["Name"], fields["Version"]
        if importlib.metadata.version(name) != version:
            raise RuntimeError(f"Installed {name} version differs from its reference wheel")
        wheels.append(dict(file=wheel.name, sha256=digest))
        dependencies.append(dict(package=name, version=version))
        locks.append(f"{name}=={version} --hash=sha256:{digest}")
    if not wheels:
        raise RuntimeError("Wheel provenance is required")
    lock = Path(__file__).with_name("reference-tool-win-py312.lock")
    expected_locks = [line for line in lock.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
    if locks != expected_locks:
        raise RuntimeError("Downloaded wheels differ from the committed reference-tool lock")
    return wheels, dependencies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wheel-directory", type=Path, required=True)
    args = parser.parse_args()
    if importlib.metadata.version("gguf") != "0.19.0":
        raise RuntimeError("The independent reference package must be gguf 0.19.0")
    wheels, dependencies = reference_provenance(args.wheel_directory)
    import gguf
    import numpy as np

    args.output.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []

    def add(name: str, data: bytes, code: str | None, description: str) -> None:
        (args.output / name).write_bytes(data)
        entries.append(dict(file=name, length=len(data), sha256=hashlib.sha256(data).hexdigest(),
                            kind="valid" if code is None else "negative", expectedError=code,
                            description=description))

    add("manual-i8.gguf", MANUAL, None, "Literal manual GGUF v3, architecture fixture, x:I8[4], default alignment 32.")
    official = args.output / "official-f32.gguf"
    writer = gguf.GGUFWriter(official, "fixture", endianess=gguf.GGUFEndian.LITTLE)
    writer.add_tensor("x", np.array([-1.0, 0.0, 0.5, 2.0], dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    add(official.name, official.read_bytes(), None,
        "Independent GGML gguf 0.19.0 GGUFWriter; x:F32[4], little endian, alignment 32; GGUFReader read-back verified.")
    for name, expected_type, expected_data in (
        ("manual-i8.gguf", gguf.GGMLQuantizationType.I8, [-128, 127, 0, -1]),
        ("official-f32.gguf", gguf.GGMLQuantizationType.F32, [-1.0, 0.0, 0.5, 2.0]),
    ):
        reader = gguf.GGUFReader(args.output / name)
        assert reader.get_field("general.architecture").contents() == "fixture"
        assert reader.alignment == 32 and len(reader.tensors) == 1
        tensor = reader.tensors[0]
        assert tensor.name == "x" and tensor.shape.tolist() == [4] and tensor.tensor_type == expected_type
        assert tensor.data.reshape(-1).tolist() == expected_data
        # Release Windows memmap before another generator run can overwrite these assets.
        del tensor, reader

    for name, length, description in (
        ("truncated-header.gguf", 23, "Header ends in metadata_count (byte 23)."),
        ("truncated-string.gguf", 69, "Architecture value declares 7 bytes but only 5 remain."),
        ("truncated-directory.gguf", 100, "Tensor offset uint64 has only 4 bytes."),
        ("truncated-data.gguf", 131, "I8[4] data contains only 3 bytes."),
    ):
        add(name, MANUAL[:length], "TruncatedFile", description)
    for name, offset, value, description in (
        ("tensor-count-limit.gguf", 8, u64(16385), "Tensor count 16385 exceeds default 16384; reject before allocating/reading entries."),
        ("metadata-count-limit.gguf", 16, u64(16385), "Metadata count 16385 exceeds default 16384; reject before allocating/reading entries."),
        ("string-length-limit.gguf", 56, u64(1048577), "Architecture string byte length 1048577 exceeds default 1 MiB; limit precedes truncation."),
        ("unknown-metadata-type.gguf", 52, u32(0xffffffff), "Unknown metadata type 0xffffffff at general.architecture; cannot infer payload length."),
        ("unknown-tensor-type.gguf", 92, u32(0xffffffff), "Unknown GGML tensor type 0xffffffff at x; layout cannot be proven."),
        ("unaligned-offset.gguf", 96, u64(1), "Relative tensor offset 1 is not divisible by default alignment 32; reject before checking EOF."),
        ("zero-dimension.gguf", 84, u64(0), "x has dimension[0]=0."),
        ("version-two.gguf", 4, u32(2), "Version 2 may be valid upstream but is outside this runtime v3 policy."),
        ("wrong-magic.gguf", 0, b"NOPE", "Magic differs from GGUF."),
    ):
        code = "InvalidFormat"
        if "limit" in name:
            code = "LimitExceeded"
        elif name == "unknown-tensor-type.gguf":
            code = "UnsupportedTensorType"
        elif name == "version-two.gguf":
            code = "UnsupportedVersion"
        add(name, patch(MANUAL, offset, value), code, description)

    add("duplicate-key.gguf", rebuild([ARCHITECTURE, ARCHITECTURE], [TENSOR]), "InvalidFormat",
        "Two identical general.architecture entries; header counts and rebuilt data start are consistent.")
    second_name = patch(TENSOR, 8, b"y")
    add("duplicate-tensor.gguf", rebuild([ARCHITECTURE], [TENSOR, patch(TENSOR, 25, u64(32))], MANUAL[128:] + bytes(28) + MANUAL[128:]),
        "InvalidFormat", "Two x names at disjoint aligned offsets 0 and 32; both ranges fit file.")
    add("overlapping-tensors.gguf", rebuild([ARCHITECTURE], [TENSOR, second_name]), "InvalidFormat",
        "Distinct x/y names both point at relative offset 0 and overlap the same 4 bytes; both ranges fit file.")
    overflow_tensor = TENSOR[:9] + u32(2) + u64(1 << 63) + u64(2) + TENSOR[21:]
    add("dimension-overflow.gguf", rebuild([ARCHITECTURE], [overflow_tensor]), "InvalidFormat",
        "x dimensions [9223372036854775808, 2] overflow the uint64 element product.")
    add("zero-dimension-count.gguf", rebuild([ARCHITECTURE], [TENSOR[:9] + u32(0) + TENSOR[21:]]), "InvalidFormat",
        "x has n_dimensions=0 and no dimension entries; following type/offset are present.")
    for name, value, value_type, code in (
        ("alignment-zero.gguf", 0, 4, "InvalidFormat"),
        ("alignment-not-multiple-eight.gguf", 10, 4, "InvalidFormat"),
        ("alignment-limit.gguf", 8192, 4, "LimitExceeded"),
        ("alignment-wrong-type.gguf", 32, 5, "InvalidFormat"),
    ):
        kv = string("general.alignment") + u32(value_type) + u32(value)
        add(name, rebuild([ARCHITECTURE, kv], [TENSOR], alignment=8192 if value == 8192 else 32), code,
            f"general.alignment type={value_type}, value={value}; 8192 is a legal multiple of 8 beyond policy 4096 (physical padding is complete).")
    split = string("split.count") + u32(2) + struct.pack("<H", 2)
    add("split-model.gguf", rebuild([ARCHITECTURE, split], [TENSOR]), "UnsupportedSplitModel",
        "split.count:uint16=2 marks an unsupported multi-file model; local tensor range remains intact.")
    # Big endian GGUF keeps ASCII magic; all numeric header, metadata and directory fields swap.
    be = b"GGUF" + struct.pack(">IQQQ", 3, 1, 1, 20) + b"general.architecture"
    be += struct.pack(">IQ", 8, 7) + b"fixture" + struct.pack(">Q", 1) + b"x"
    be += struct.pack(">IQIQ", 1, 4, 24, 0) + bytes(24) + MANUAL[128:]
    assert len(be) == 132
    add("big-endian.gguf", be, "UnsupportedEndian", "Well-formed big-endian v3 numeric fields, ASCII GGUF magic, unchanged I8 payload.")

    manifest = dict(schemaVersion=1,
                    scope="Asset integrity and future reader expectations only; no production parser acceptance has run.",
                    referenceTool=dict(package="gguf", version="0.19.0", python=platform.python_version(),
                                       platform=platform.system() + " " + platform.machine(), readBackVerified=True,
                                       dependencies=dependencies, wheels=wheels),
                    fixtures=entries)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(entries)} assets; both valid files independently read back with gguf 0.19.0.")


if __name__ == "__main__":
    main()
