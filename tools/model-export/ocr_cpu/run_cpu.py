"""Run one or more local text crops with a verified Maomi-OCR-CPU GGUF pair."""

import argparse
import hashlib
from io import BytesIO
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from evaluate import recognize, server


def text_fields(text, profile):
    """Preserve the raw result when a Slim completion starts with an empty wrapper."""
    if profile == "ovisocr3-slim":
        trimmed = re.sub(r"\A<think>\s*</think>\r?\n(?:\r?\n)?", "", text, count=1)
        if trimmed != text and trimmed.strip():
            return {"text": trimmed, "raw_text": text}
    return {"text": text}


def load_pair(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    files = []
    for role in ("language", "vision"):
        spec = manifest["artifacts"][role]
        name = spec["file"]
        path = folder / name
        if (
            Path(name).name != name
            or not name.endswith(".gguf")
            or path.stat().st_size != spec["bytes"]
        ):
            raise ValueError(f"Invalid {role} GGUF in {folder}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
                raise ValueError(f"GGUF checksum mismatch: {path}")
        files.append(path)
    return *files, manifest.get("prompt") or manifest["eval"]["quantized"]["prompt"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Model subdirectory containing manifest.json"
    )
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--server", default="llama-server")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--prompt")
    args = parser.parse_args()
    args.min_tokens = None
    args.model, args.mmproj, prompt = load_pair(args.directory)
    manifest = json.loads((args.directory / "manifest.json").read_text(encoding="utf8"))
    args.edge = manifest.get("profile") in {
        "ovisocr3-edge",
        "ovisocr3-balanced",
        "ovisocr3-slim",
    }
    if args.threads is None:
        args.threads = 2 if args.edge else 8
    if args.max_tokens is None:
        args.max_tokens = 96 if args.edge else 512
    limit = 256 if args.edge else 4095
    if args.threads < 1 or not 1 <= args.max_tokens <= limit:
        parser.error(f"Expected positive threads and 1 to {limit} tokens")
    with TemporaryDirectory() as tmp:
        log = Path(tmp) / "server.log"
        try:
            with server(args, log) as (client, url):
                for path in args.images:
                    with Image.open(path) as src:
                        img = ImageOps.exif_transpose(src).convert("RGBA")
                        white = Image.new("RGB", img.size, "white")
                        white.paste(img, mask=img.getchannel("A"))
                        buf = BytesIO()
                        white.save(buf, "PNG")
                    text, finish, ms = recognize(
                        client,
                        url,
                        buf.getvalue(),
                        args.prompt or prompt,
                        args.max_tokens,
                    )
                    print(
                        json.dumps(
                            dict(
                                image=str(path),
                                **text_fields(text, manifest.get("profile")),
                                finish=finish,
                                ms=ms,
                            ),
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
        except RuntimeError as exc:
            if log.exists():
                raise RuntimeError(
                    log.read_text(encoding="utf8", errors="replace")[-1600:]
                ) from exc
            raise


if __name__ == "__main__":
    main()
