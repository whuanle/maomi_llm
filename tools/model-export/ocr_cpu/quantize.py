"""Quantize a verified language GGUF and its vision encoder as a pair."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import gguf

CATALOG = json.loads(Path(__file__).with_name("gguf.json").read_text(encoding="utf8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect_model(path):
    reader = gguf.GGUFReader(path)
    arch = reader.get_field("general.architecture").contents()
    shapes = {t.name: tuple(map(int, t.shape)) for t in reader.tensors}
    if not shapes or len(shapes) != len(reader.tensors):
        raise ValueError(f"Invalid tensor inventory in {path}")
    meta = dict(
        architecture=arch,
        elements=sum(int(t.n_elements) for t in reader.tensors),
        types=dict(Counter(t.tensor_type.name for t in reader.tensors)),
    )
    return meta, shapes


def check_pair(src, dst):
    before, shapes = inspect_model(src)
    after, new_shapes = inspect_model(dst)
    if before["architecture"] != after["architecture"] or shapes != new_shapes:
        raise ValueError(f"Changed architecture or tensor shapes in {dst}")
    if dst.stat().st_size >= src.stat().st_size or not any(
        k.startswith("Q") for k in after["types"]
    ):
        raise ValueError(f"Not compressed: {dst}")
    return dict(
        file=dst.name,
        bytes=dst.stat().st_size,
        sha256=sha256(dst),
        source=src.name,
        source_bytes=src.stat().st_size,
        **after,
    )


def convert(
    name,
    spec,
    source,
    output,
    quantizer,
    threads,
    text_type,
    vision_type,
    *,
    edge=None,
):
    if edge:
        if name != "OvisOCR3":
            raise ValueError("The edge profile is validated only for OvisOCR3")
        text_type, embedding = {
            "compact": ("Q3_K_S", "Q3_K"),
            "balanced": ("Q3_K_M", "Q4_0"),
        }[edge]
        vision_type = "Q4_0"
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    files = spec["files"]
    if len(files) != 2 or sum("mmproj" in f.lower() for f in files) != 1:
        raise ValueError("Expected a model and a matching mmproj")
    for filename, digest in files.items():
        if Path(filename).name != filename or sha256(source / filename) != digest:
            raise ValueError(f"Source checksum mismatch: {filename}")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(spec, text=text_type, vision=vision_type, artifacts={})
    if edge:
        report.update(
            profile="ovisocr3-edge" if edge == "compact" else "ovisocr3-balanced",
            token_embedding=embedding,
        )
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "export"
        stage.mkdir()
        for filename in files:
            vision = "mmproj" in filename.lower()
            profile = vision_type if vision else text_type
            prefix = "mmproj-" if vision else ""
            src = source / filename
            suffix = ("-edge" if edge == "compact" else "-balanced") if edge else ""
            dst = stage / f"{prefix}{name}-{profile}{suffix}.gguf"
            opts = (
                ["--token-embedding-type", embedding.lower()]
                if edge and not vision
                else []
            )
            run = subprocess.run(
                [quantizer, *opts, src, dst, profile, str(threads)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            if run.returncode:
                raise RuntimeError(run.stdout[-1800:].decode(errors="replace"))
            row = check_pair(src, dst)
            report["artifacts"]["vision" if vision else "language"] = row
            print(dst.name, row["bytes"], row["types"], flush=True)
        (stage / "manifest.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf8"
        )
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=CATALOG)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quantizer", default="llama-quantize")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--text", choices=["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"], default=None
    )
    parser.add_argument("--vision", choices=["Q4_0", "Q5_0", "Q8_0"])
    parser.add_argument(
        "--edge",
        choices=["compact", "balanced"],
        help="OvisOCR3 only: Q3_K_S/Q3_K or Q3_K_M/Q4_0, both with Q4_0 vision",
    )
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.edge and (args.name != "OvisOCR3" or args.text or args.vision):
        parser.error("--edge requires OvisOCR3 and selects both quantization types")
    if args.threads < 1:
        parser.error("--threads must be positive")
    spec = CATALOG[args.name]
    if args.download and "checkpoint_sha256" in spec:
        parser.error(
            "Convert the original Safetensors checkpoint to F16 first. See README.md"
        )
    if args.download:
        from huggingface_hub import hf_hub_download

        for filename in spec["files"]:
            hf_hub_download(
                spec["repo"], filename, revision=spec["revision"], local_dir=args.source
            )
    convert(
        args.name,
        spec,
        args.source,
        args.output,
        args.quantizer,
        args.threads,
        args.text or spec["text"],
        args.vision or "Q8_0",
        edge=args.edge,
    )


if __name__ == "__main__":
    main()
