"""Export pinned Maomi BF16 translation tensors as standalone CPU GGUF files."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import gguf
import numpy as np

SOURCE = "487d821908d88bb41a4c940cd4695b791ecd92430b0600a1a3a0dcf321266cbb"
MANIFEST = "1d0308f986300d7385c5c5eaa9882e9b7135ccb07d4690e3ac699065ebb93ada"
QT = gguf.GGMLQuantizationType
# Model digest, pinned manifest, pinned configuration.
PROFILES = {
    "maomihunyuan": (SOURCE, MANIFEST, "96abc53dc08ad42af6ec45a2136bb85faeb74720341c50d5cf6fc1b17efb5ab4"),
    "maomiplamo": ("2443d2d7ce62aa0353f692e42bc128e72596cda3d99cabb9afbf2b9b0ac698fc",
                   "b121da98989c8d6f2e7a96212198cf6a557100277f86a360b7a0e5e9854664fc",
                   "52c229eaaa3b0abd9c2eef1e29e2ef4cd6e0bf44eaa0174967b103cf8cfe72fe"),
    "maomiindextranslate": ("8101f43f927c614d8e8db09819a7d5c76c55589b9245d8c6df05950fa34d0685",
                            "db1b9a372dddedf6ba8d9e2c9d6ec3fc0fd9e8ece25c8132ab8fe092759301cc",
                            "ca28c0d8123a4405ec3b3f48e2501c5220309ae35a9b865780e0f1851f883790"),
}


def matrix_type(encoding, name):
    if encoding != "Q4_K_M":
        return QT[encoding]
    # Protect both sides of the vocabulary and V/down in every layer.
    # Fused QKV rows share one encoding, including the linear attention blocks.
    protected = ("embed_tokens.weight", "lm_head.weight", ".v_proj.weight", ".down_proj.weight",
                 ".qkv_proj.weight", ".in_proj_qkv.weight")
    return QT.Q6_K if name.endswith(protected) else QT.Q4_K


def q8_0(x):
    # An all-subnormal block in IndexTranslate can overflow the reference
    # encoder's FP32 reciprocal. Its FP16 scale rounds to zero in any case.
    blocks = x.reshape(-1, 32)
    tiny = np.max(np.abs(blocks), axis=1) < np.float32(1e-34)
    if tiny.any():
        blocks = blocks.copy()
        blocks[tiny] = 0
    return gguf.quants.quantize(blocks.reshape(x.shape), QT.Q8_0)


def q6_k(x):
    """Signed 6-bit groups of 16 with 8-bit scales and one FP16 base per 256."""
    groups = x.reshape(-1, 16, 16)
    step = np.maximum(groups.max(axis=2) / 31, -groups.min(axis=2) / 32)
    base = (step.max(axis=1, keepdims=True) / 127).astype("<f2")
    d = base.astype(np.float32)
    scales = np.rint(step / np.where(d == 0, 1, d)).clip(0, 127).astype(np.uint8)
    denom = (d * scales)[:, :, None]
    values = np.rint(groups / np.where(denom == 0, 1, denom)).clip(-32, 31)
    q = (values + 32).astype(np.uint8).reshape(-1, 2, 4, 32)
    low = (q[:, :, :2] & 15) | (q[:, :, 2:] << 4)
    top = q >> 4
    high = top[:, :, 0] | (top[:, :, 1] << 2) | (top[:, :, 2] << 4) | (top[:, :, 3] << 6)
    blocks = np.concatenate((low.reshape(-1, 128), high.reshape(-1, 64), scales, base.view(np.uint8)), axis=1)
    return blocks.reshape(x.shape[0], -1)


def q4_k(x):
    """Affine min/max per 32 weights, shared FP16 bases per 256 weights."""
    groups = x.reshape(-1, 8, 32)
    offset = np.maximum(-groups.min(axis=2), 0)
    scale = (np.maximum(groups.max(axis=2), 0) + offset) / 15

    def pack(values):
        base = (values.max(axis=1, keepdims=True) / 63).astype("<f2")
        d = base.astype(np.float32)
        levels = np.rint(values / np.where(d == 0, 1, d)).clip(0, 63).astype(np.uint8)
        return base.view(np.uint8), levels, (d * levels)[:, :, None]

    d, sc, step = pack(scale)
    dm, mn, bias = pack(offset)
    codes = np.rint((groups + bias) / np.where(step == 0, 1, step)).clip(0, 15).astype(np.uint8)
    params = np.concatenate((sc[:, :4] | ((sc[:, 4:] >> 4) << 6),
                             mn[:, :4] | ((mn[:, 4:] >> 4) << 6),
                             (sc[:, 4:] & 15) | (mn[:, 4:] << 4)), axis=1)
    pairs = codes[:, 0::2] | (codes[:, 1::2] << 4)
    result = np.concatenate((d, dm, params, pairs.reshape(-1, 128)), axis=1)
    return result.reshape(x.shape[0], -1)


def expand(bits):
    return (bits.astype("<u4") << 16).view("<f4")


def export(root, destination, architecture, encoding, header, start, manifest, config):
    model = root / "model.safetensors"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        path = Path(temp) / "weights.gguf"
        writer = gguf.GGUFWriter(path, architecture, use_temp_file=True)
        writer.add_quantization_version(2)
        writer.add_string(architecture + ".encoding", encoding)
        writer.add_string(architecture + ".config", config)
        writer.add_string(architecture + ".source_manifest", manifest)
        error = energy = 0.0
        try:
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                dtype = info["dtype"]
                a = np.memmap(model, mode="r", offset=start + info["data_offsets"][0],
                              dtype={"BF16": "<u2", "I8": "i1", "I64": "<i8", "F32": "<f4"}[dtype],
                              shape=tuple(info["shape"]))
                # The Index position IDs retain all I64 bits as byte storage.
                if dtype == "I64":
                    writer.add_tensor(name, a.view("i1"))
                    continue
                if dtype != "BF16" or a.ndim != 2:
                    writer.add_tensor(name, expand(a) if dtype == "BF16" else a)
                    continue
                kind = matrix_type(encoding, name)
                # Bound the expanded working set even for the tied vocabulary.
                scratch = Path(temp) / "matrix.bin"
                packed = np.memmap(scratch, mode="w+", dtype=np.uint8,
                                   shape=gguf.quant_shape_to_byte_shape(a.shape, kind))
                for i in range(0, len(a), 512):
                    x = expand(a[i:i+512])
                    if kind == QT.Q4_K:
                        codes = q4_k(x)
                    elif kind == QT.Q6_K:
                        codes = q6_k(x)
                    else:
                        codes = q8_0(x)
                    decoded = gguf.quants.dequantize(codes, kind)
                    if not np.isfinite(decoded).all():
                        raise ValueError(name)
                    energy += np.sum(x * x, dtype=np.float64)
                    error += np.sum((decoded - x) ** 2, dtype=np.float64)
                    packed[i:i+len(x)] = codes
                writer.add_tensor(name, packed, raw_dtype=kind)
                del packed
                scratch.unlink()
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        path.rename(destination)
    print(architecture, encoding, destination.stat().st_size, "relative_L2", (error / energy) ** .5, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--formats", nargs="+", choices=["Q8_0", "Q4_K", "Q4_K_M"], default=["Q8_0", "Q4_K"])
    args = parser.parse_args()
    if sys.byteorder != "little":
        raise RuntimeError("Little-endian host required")
    manifest = (args.source / "export-manifest.json").read_bytes()
    identity = hashlib.sha256(manifest).hexdigest()
    architecture = next((a for a, v in PROFILES.items() if v[1] == identity), None)
    if architecture is None:
        raise ValueError("Unexpected source manifest")
    digest, _, config_digest = PROFILES[architecture]
    config = (args.source / "config.json").read_bytes()
    if hashlib.sha256(config).hexdigest() != config_digest:
        raise ValueError("Unexpected source config")
    with (args.source / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("Unexpected BF16 source")
        f.seek(0)
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        start = f.tell()
    for name in args.formats:
        export(args.source, args.output / (name.lower() + ".gguf"), architecture, name, header, start,
               manifest.decode(), config.decode())


if __name__ == "__main__":
    main()
