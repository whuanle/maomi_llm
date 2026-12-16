"""Route short single lines to Maomi.LLM and document images to OvisOCR3."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from PIL import Image, ImageOps

from evaluate import recognize, server
from run_cpu import load_pair, text_fields

DOCUMENT = "Convert this page to Markdown. Preserve tables as HTML with all rows and columns. Use LaTeX for formulas. Output only the result."


def choose(image, task):
    w, h = image.size
    fits = w * 48 <= h * 320
    if task == "line" and not fits:
        raise ValueError("Line exceeds 320 × 48 aspect ratio. Use region.")
    if task != "auto":
        return task
    if h > 192 or w > 1800 or w < h:
        return "page"
    if not fits or h > 80 or w < 2 * h:
        return "region"
    # Only use the small CTC model for a single dark text band.
    gray = image.convert("L")
    pixels = gray.tobytes()
    rows = [
        y for y in range(h) if sum(v < 155 for v in pixels[y * w : (y + 1) * w]) >= 2
    ]
    if not rows or any(b - a > max(3, h // 12) for a, b in zip(rows, rows[1:])):
        return "region"
    return "line"


def vision_pair(folder):
    if not folder:
        raise ValueError("Provide --vision with the OvisOCR3 model directory")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    if manifest.get("base") != "ATH-MaaS/OvisOCR3":
        raise ValueError("Only the OvisOCR3 pair has been tested for this route")
    return (*load_pair(folder), manifest.get("profile", folder.name))


def run(args, tmp):
    files = []
    groups = {"line": [], "region": [], "page": []}
    for i, path in enumerate(args.images):
        with Image.open(path) as raw:
            rgba = ImageOps.exif_transpose(raw).convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
            route = choose(image, args.task)
            png = tmp / f"{i}.png"
            image.save(png)
        files.append(png)
        groups[route].append(i)
    results = {}
    if groups["line"]:
        if not args.line_dll or not args.line_model:
            raise ValueError("Provide --line-dll and --line-model for short text")
        cmd = ["dotnet", args.line_dll, args.line_model]
        for start in range(0, len(groups["line"]), 64):
            batch = groups["line"][start : start + 64]
            result = subprocess.run(
                [*cmd, *(files[i] for i in batch)], capture_output=True, check=False
            )
            if result.returncode:
                raise RuntimeError(
                    result.stderr.decode("utf8", errors="replace")[-1600:]
                )
            for i, line in zip(batch, result.stdout.splitlines(), strict=True):
                row = json.loads(line)
                if args.task == "auto" and (
                    not row["text"].strip() or row["confidence"] < args.min_confidence
                ):
                    groups["region"].append(i)
                else:
                    results[i] = dict(route="line", **row)
    if groups["region"] or groups["page"]:
        pairs = {}
        for route in ("region", "page"):
            if not groups[route]:
                continue
            page = route == "page"
            folder = (args.page_vision or args.vision) if page else args.vision
            if folder not in pairs:
                pairs[folder] = vision_pair(folder)
            model, mmproj, prompt, profile = pairs[folder]
            if page and profile == "ovisocr3-slim":
                raise ValueError(
                    "Slim is for text regions. Provide --page-vision with Balanced."
                )
            config = SimpleNamespace(
                server=args.server,
                model=model,
                mmproj=mmproj,
                edge=True,
                page=page,
                threads=args.threads,
            )
            log = tmp / (route + ".log")
            try:
                with server(config, log) as (client, url):
                    for i in groups[route]:
                        text, finish, ms = recognize(
                            client,
                            url,
                            files[i].read_bytes(),
                            DOCUMENT if page else prompt,
                            512 if page else 96,
                        )
                        results[i] = dict(
                            route=route,
                            model=model.name,
                            **text_fields(text, profile),
                            finish=finish,
                            ms=ms,
                        )
            except RuntimeError as exc:
                detail = (
                    log.read_text(encoding="utf8", errors="replace")[-1000:]
                    if log.exists()
                    else ""
                )
                raise RuntimeError(f"{exc}\n{detail}") from exc
    return [dict(image=str(path), **results[i]) for i, path in enumerate(args.images)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", type=Path, nargs="+")
    p.add_argument("--task", choices=["auto", "line", "region", "page"], default="auto")
    p.add_argument("--line-dll", type=Path)
    p.add_argument("--line-model", type=Path)
    p.add_argument("--vision", type=Path)
    p.add_argument(
        "--page-vision",
        type=Path,
        help="Separate unpruned OvisOCR3 directory for pages",
    )
    p.add_argument("--server", default="llama-server")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--min-confidence", type=float, default=0.85)
    args = p.parse_args()
    if args.threads < 1 or not 0 <= args.min_confidence <= 1:
        p.error("Expected positive threads and confidence in [0, 1]")
    with TemporaryDirectory() as tmp:
        for row in run(args, Path(tmp)):
            print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
