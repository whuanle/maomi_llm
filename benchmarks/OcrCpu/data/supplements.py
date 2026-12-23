"""Additional disjoint detection labels, mobile-capture pages and input limits."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import subprocess
import sys
from urllib.parse import quote

from PIL import Image, ImageDraw
import pyarrow.parquet as pq

from build import ROOT, SEED, dump, encoded, freeze, save_asset, verify_sources

REAL5 = "https://huggingface.co/datasets/PaddlePaddle/Real5-OmniDocBench/resolve/1db6dc4fb3ce6eea762f6b23cedfec10918d7566/"


def detection():
    # Reserve three warm-up and five development receipts before selecting 100 for evaluation.
    seen = {json.loads(line)["source_sha256"] for line in (ROOT / "pages.jsonl").read_bytes().splitlines()}
    index = 0
    for batch in pq.ParquetFile(ROOT / "sroie.parquet").iter_batches(8):
        for row in batch.to_pylist():
            raw = row["image"]["bytes"]
            digest = sha256(raw).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            fields = list(zip(row["bboxes"], row["words"], strict=True))
            yield index, row["key"], "sroie", "scans", raw, fields, {"keys": row["entities"]}
            index += 1
            if index == 108:
                return
    raise ValueError("Insufficient distinct receipts")


def mobile(download):
    files = json.loads(Path(__file__).with_name("real5.json").read_bytes())
    for i, item in enumerate(files):
        name = item["path"]
        path = ROOT / f"real5/{i}.jpg"
        if not path.exists() and download:
            subprocess.run(
                ["curl", "-fsSL", "--retry", "3", "-o", str(path), REAL5 + quote(name)], check=True
            )
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError(f"Source mismatch: {path}")
        group = name.split("/")[0].removeprefix("Real5-OmniDocBench-")
        yield i, f"real5-{i:02}", "real5", group, raw, [], {"origin": name}


def boundaries():
    for name, width, height, split, expected in (
        ("warm-edge", 200, 150, "warm", "ok"),
        ("unit", 1, 1, "test", "ok"),
        ("strip", 4096, 1, "test", "ok"),
        ("column", 1, 4096, "test", "ok"),
        ("odd", 255, 127, "test", "ok"),
        ("over-width", 4097, 64, "test", "reject"),
        ("over-height", 64, 4097, "test", "reject"),
        ("over-rgb", 2400, 2400, "test", "reject"),
    ):
        image = Image.new("RGB", (width, height), "white")
        raw = encoded(image, "PNG")
        row = save_asset("edges", name, raw, Image.open(BytesIO(raw)))
        yield dict(row, group="limits", split=split, expected=expected)
    for rotation in (1, 3, 6, 8):
        image = Image.new("RGB", (291, 115), "white")
        ImageDraw.Draw(image).text((13, 25), f"OCR 5268-{rotation}", fill="black", font_size=30)
        exif = Image.Exif()
        exif[274] = rotation
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=96, exif=exif)
        row = save_asset("edges", f"exif-{rotation}", buf.getvalue(), image=Image.open(buf))
        yield dict(row, split="test", expected="ok", group="exif", orientation=rotation)
    for name, raw in (("empty", b""), ("truncated", bytes.fromhex("89504E470D0A1A0A"))):
        path = f"edges/{name}.png"
        (ROOT / path).write_bytes(raw)
        yield dict(
            id=name,
            path=path,
            group="invalid",
            split="test",
            expected="reject",
            width=0,
            height=0,
            sha256=sha256(raw).hexdigest(),
        )


if __name__ == "__main__":
    fetch = "--download" in sys.argv
    verify_sources(fetch)
    for folder in ("edges", "real5"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    pages, _ = freeze(detection())
    for i, page in enumerate(pages):
        page["split"] = "warm" if i < 3 else "tune" if i < 8 else "test"
    random.Random(SEED).shuffle(pages)
    dump("detection", pages)
    photos, _ = freeze(mobile(fetch))
    for i, page in enumerate(photos):
        page["split"] = "warm" if i < 3 else "tune" if i < 5 else "test"
        # Real5 reuses OmniDocBench document labels, with no aligned line boxes.
        for key in ["boxes", "nboxes", "width320"]:
            del page[key]
    random.Random(SEED).shuffle(photos)
    dump("mobile", photos)
    dump("edges", list(boundaries()))
