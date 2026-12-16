"""Prune the tied vocabulary and fit narrower FFNs to the OvisOCR3 F16 teacher."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import gguf
import numpy as np

from quantize import CATALOG, sha256, check_pair

SPEC = CATALOG["OvisOCR3"]
VOCAB = "tokenizer.ggml."
D = 3584
LAYERS = 24


def select(tokens, types, merges, english=48000, chinese=138000):
    # Intervals are specific to this checksummed Qwen35 tokenizer.
    parents = {a + b: (a, b) for a, b in (s.split(" ") for s in merges)}
    literal = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    escaped = [i for i in range(256) if i not in literal]
    mapping = dict(
        zip(
            map(chr, literal + list(range(256, 256 + len(escaped)))),
            literal + escaped,
            strict=True,
        )
    )
    keep = set()

    def add(a):
        if a not in keep:
            keep.add(a)
            for child in parents.get(a, ()):
                add(child)

    for i, (a, kind) in enumerate(zip(tokens, types, strict=True)):
        if (
            i < english
            or 95800 <= i < chinese
            or kind != 1
            or len(bytes(mapping[c] for c in a).decode("utf8", "replace").strip()) <= 1
        ):
            add(a)
    ids = [i for i, a in enumerate(tokens) if a in keep]
    rules = [
        s
        for s in merges
        if s.replace(" ", "") in keep and all(a in keep for a in s.split(" "))
    ]
    return ids, rules


def fit(x, down, width, ridge, *, refit=True):
    """Minimize teacher output error with a ridge penalty on retained weight changes."""
    import torch

    if x.shape[1] != down.shape[1] or not 0 < width < x.shape[1] or ridge <= 0:
        raise ValueError("Invalid channel dimensions or penalty")
    if not torch.isfinite(x).all() or not torch.isfinite(down).all():
        raise ValueError("Invalid teacher features")
    importance = x.square().sum(0) * down.square().sum(0)
    order = importance.argsort(descending=True, stable=True)
    keep = order[:width].sort().values
    if not refit:
        return keep.numpy(), down.index_select(1, keep).numpy(), 1.0
    removed = order[width:]
    a = x.index_select(1, keep)
    target = x.index_select(1, removed) @ down.index_select(1, removed).T
    gram = a.T @ a
    gram.diagonal().add_(ridge * gram.diagonal().mean().clamp_min(1e-8))
    correction = torch.cholesky_solve(a.T @ target, torch.linalg.cholesky(gram))
    ratio = float(
        (a @ correction - target).square().sum()
        / target.square().sum().clamp_min(1e-12)
    )
    return (
        keep.numpy(),
        (down.index_select(1, keep) + correction.T).contiguous().numpy(),
        ratio,
    )


def compress(reader, dst, features, width, ridge, refit):
    fields = {
        k: v.contents() for k, v in reader.fields.items() if not k.startswith("GGUF.")
    }
    arrays = {t.name: t.data for t in reader.tensors}
    tokens, types, merges = (
        fields[VOCAB + k] for k in ("tokens", "token_type", "merges")
    )
    if (
        len(tokens) != 248320
        or arrays["token_embd.weight"].shape != (248320, 1024)
        or "output.weight" in arrays
    ):
        raise ValueError("Unexpected tokenizer or untied weights")
    ids, rules = select(tokens, types, merges)
    arrays["token_embd.weight"] = arrays["token_embd.weight"][ids]
    for k in fields:
        if k.endswith("_token_id"):
            fields[k] = ids.index(fields[k])
    fields[VOCAB + "tokens"] = [tokens[i] for i in ids]
    fields[VOCAB + "token_type"] = [types[i] for i in ids]
    fields[VOCAB + "merges"] = rules
    stats = []
    widths = [D] * LAYERS
    if width < D:
        import torch
        # This backend requires one common width in every layer.

        for i in range(LAYERS):
            path = features / f"{i}.f32"
            if path.stat().st_size % (4 * D) or path.stat().st_size < 4 * D * width:
                raise ValueError(f"Missing or insufficient activations: {path}")
            a = torch.from_numpy(np.memmap(path, dtype="<f4", mode="c").reshape(-1, D))
            prefix = f"blk.{i}.ffn_"
            key = prefix + "down.weight"
            down = torch.from_numpy(arrays[key].astype(np.float32))
            if stats and len(a) != stats[0]["rows"]:
                raise ValueError("Expected equal token counts at all layers")
            keep, new, ratio = fit(a, down, width, ridge, refit=refit)
            arrays[key] = new.astype(np.float16)
            if not np.isfinite(arrays[key]).all():
                raise ValueError(f"Invalid fitted weights for block {i}")
            for part in ("up.weight", "gate.weight"):
                arrays[prefix + part] = arrays[prefix + part][keep]
            widths[i] = width
            stats.append(
                dict(
                    layer=i, rows=len(a), sha256=sha256(path), residual_mse_ratio=ratio
                )
            )
            print(i, len(a), round(ratio, 4), flush=True)
        fields["qwen35.feed_forward_length"] = width
    count = sum(int(a.size) for a in arrays.values())
    if count != 752393024 - 1024 * (len(tokens) - len(ids)) - 3 * 1024 * LAYERS * (
        D - width
    ):
        raise ValueError("Unexpected parameter count")
    fields["general.size_label"] = f"{round(count/1e6)}M"
    fields["general.name"] = f"OvisOCR3 Slim V{len(ids)} FFN{width}"
    writer = gguf.GGUFWriter(dst, "qwen35")
    for k, v in fields.items():
        if k == "general.architecture":
            continue
        ty = reader.fields[k].types
        writer.add_key_value(k, v, ty[0], sub_type=ty[1] if len(ty) > 1 else None)
    for t in reader.tensors:
        writer.add_tensor(t.name, arrays[t.name], raw_dtype=t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return dict(
        vocab=len(ids),
        ffn_widths=widths,
        language_elements=count,
        fit=stats,
        ridge=ridge if stats and refit else None,
    )


def export(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    for name, digest in SPEC["files"].items():
        if sha256(args.source / name) != digest:
            raise ValueError(f"Source checksum mismatch: {name}")
    if args.width < D:
        import torch

        torch.set_num_threads(args.threads)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "export"
        stage.mkdir()
        slim = Path(tmp) / "OvisOCR3-Slim.f16.gguf"
        stats = compress(
            gguf.GGUFReader(args.source / "OvisOCR3.f16.gguf"),
            slim,
            args.features,
            args.width,
            0.25,
            not args.prune_only,
        )
        print("Language parameters", stats["language_elements"], flush=True)
        report = dict(
            SPEC,
            profile="ovisocr3-slim",
            text=args.text,
            token_embedding=args.embedding,
            vision="Q4_0",
            pruning=stats,
            artifacts={},
        )
        for role, src, opts, kind in [
            (
                "language",
                slim,
                ["--token-embedding-type", args.embedding.lower()],
                report["text"],
            ),
            ("vision", args.source / "OvisOCR3.mmproj-f16.gguf", [], report["vision"]),
        ]:
            dst = stage / (
                ("mmproj-" if role == "vision" else "")
                + f"OvisOCR3-Slim-{args.width}-{kind}.gguf"
            )
            cmd = [args.quantizer, *opts, src, dst, kind, str(args.threads)]
            run = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if run.returncode:
                raise RuntimeError(run.stdout[-1500:].decode(errors="replace"))
            row = check_pair(src, dst)
            if role == "language":
                if row["elements"] != stats["language_elements"]:
                    raise ValueError("Shape mismatch")
                row["source_sha256"] = sha256(src)
            report["artifacts"][role] = row
            print(row, flush=True)
        (stage / "manifest.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf8"
        )
        stage.rename(args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--features", type=Path)
    p.add_argument(
        "--prune-only",
        action="store_true",
        help="Control run without layer-wise distillation",
    )
    p.add_argument(
        "--width",
        type=int,
        choices=[1536, 1792, 2048, 2560, 2816, 3072, 3328, D],
        default=D,
    )
    p.add_argument("--text", choices=["Q3_K_M", "Q3_K_S"], default="Q3_K_M")
    p.add_argument("--embedding", choices=["Q4_0", "Q3_K"], default="Q4_0")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--quantizer", default="llama-quantize")
    args = p.parse_args()
    if args.threads < 1 or (args.width < D and not args.features):
        p.error("Expected positive threads and --features for FFN pruning")
    export(args)
