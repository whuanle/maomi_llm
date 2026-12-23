"""Freeze OCR evaluation inputs, retaining upstream image IDs and original bytes' hashes."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import random
import subprocess
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3] / "artifacts/ocr-cpu/data"
XFUND = "https://github.com/doc-analysis/XFUND/releases/download/v1.0/"
SROIE = "https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE/resolve/bffe40c26759f3376ec2b3ae9031dbba54cd587c/data/"
CORD = "https://huggingface.co/datasets/naver-clova-ix/cord-v2/resolve/7f0115a4b758a71d6473b8d085751692da2fef98/data/"
INPUTS = {
    "zh.val.zip": (XFUND + "zh.val.zip", "a30e6e5c274ea8236c9b00c46ab96d59829a5bcd08baee966fa433028b644456"),
    "zh.val.json": (
        XFUND + "zh.val.json",
        "b11140881255916a16670ea5006295d0185b8376287aa4aa76ae4e1107f61e3d",
    ),
    "sroie.parquet": (
        SROIE + "test-00000-of-00001.parquet",
        "04f8f31b45944cc6e6459a7a95c851a721fc93ffec0a5c29ece9ded734a684c2",
    ),
    "cord.parquet": (
        CORD + "test-00000-of-00001-9c204eb3f4e11791.parquet",
        "51c65f1788faff392abe2a0b55b023eb23e9be551c509138eaa3a832514224e7",
    ),
}
SEED = 122207
N = 23


def verify_sources(fetch):
    for name, (url, expected) in INPUTS.items():
        path = ROOT / name
        if not path.exists() and fetch:
            subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(path), url], check=True)
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Missing or invalid {name}. Check source or run with --download.")


def source_pages():
    zh = json.loads((ROOT / "zh.val.json").read_bytes())["documents"]
    with ZipFile(ROOT / "zh.val.zip") as archive:
        for i, doc in enumerate(zh[:N]):
            name = doc["img"]["fname"]
            fields = [(x["box"], x["text"]) for x in doc["document"]]
            yield i, name[:-4], "xfund", "forms", archive.read(name), fields, {"uid": doc["uid"]}
    data = pq.ParquetFile(ROOT / "sroie.parquet")
    # Two SROIE IDs encode the same receipt bytes. Select first N distinct images.
    distinct = {}
    for record in next(data.iter_batches(N + 5)).to_pylist():
        distinct.setdefault(sha256(record["image"]["bytes"]).digest(), record)
    for i, row in enumerate(list(distinct.values())[:N]):
        fields = list(zip(row["bboxes"], row["words"], strict=True))
        yield i, row["key"], "sroie", "scans", row["image"]["bytes"], fields, {"keys": row["entities"]}
    data = pq.ParquetFile(ROOT / "cord.parquet")
    for i, row in enumerate(next(data.iter_batches(N)).to_pylist()):
        gt = json.loads(row["ground_truth"])
        fields = []
        for line in gt["valid_line"]:
            words = line["words"]
            if not words:
                continue
            points = [word["quad"] for word in words]
            xs = [p[f"x{j}"] for p in points for j in range(1, 5)]
            ys = [p[f"y{j}"] for p in points for j in range(1, 5)]
            fields.append(([min(xs), min(ys), max(xs), max(ys)], " ".join(w["text"] for w in words)))
        yield i, f'cord-{gt["meta"]["image_id"]}', "cord", "photos", row["image"]["bytes"], fields, {}


def encoded(image, fmt):
    buf = BytesIO()
    image.save(buf, format=fmt, quality=95)
    return buf.getvalue()


def controls(font):
    # Programmatic controls for exact labels, extreme aspect ratios and zero text.
    for group in ("ui", "wide"):
        for i in range(N):
            face = ImageFont.truetype(str(font), 18 + (i * 7) % 17)
            if group == "ui":
                w, h = 480 + 67 * (i % 8), 156 + 41 * (i % 6)
                lines = [
                    ["发票记录", "Invoice", "支付成功", "Receipt details", "本月账单"][i % 5],
                    f"Order ID  A{i * 413 + 21172}",
                    f"¥ {i * 56 + 17}.{(i * 21) % 100:02}",
                    f"2026-{i % 12 + 1:02}-{i + 1:02}",
                ][: 1 + (i % 4)]
                if i == N - 1:
                    lines = []
                h = max(h, 32 + 50 * len(lines))
            else:
                lines = [
                    f"物流单号 CN-{14813847 + 247 * i}  查询地址 {i + 1}号仓库  "
                    + (" 出库记录 Warehouse 72-A" * (1 + i % 5))
                ]
                w, h = math.ceil(face.getlength(lines[0])) + 60, 80 + i % 6 * 9
            image = Image.new("RGB", (w, h), "#f3f5f9" if i % 2 else "white")
            canvas = ImageDraw.Draw(image)
            fields = []
            for row, text in enumerate(lines):
                pos = (18 + i % 9, 16 + row * 50)
                canvas.text(pos, text, font=face, fill="#1c293a")
                box = canvas.textbbox(pos, text, font=face)
                assert box[2] <= w and box[3] <= h
                fields.append((box, text))
            fmt = ("PNG", "WEBP", "JPEG")[i % 3]
            yield i, f"{group}-{i:02}", "render", group, encoded(image, fmt), fields, {}


def save_asset(folder, name, raw, image):
    suffix = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}[image.format]
    path = f"{folder}/{name}.{suffix}"
    (ROOT / path).write_bytes(raw)
    return dict(
        id=name,
        path=path,
        sha256=sha256(raw).hexdigest(),
        width=image.width,
        height=image.height,
        format=image.format,
    )


def workload(w, h):
    width = math.ceil(48 * w / h)
    return {"width48": width, "width320": min(320, width)}


def freeze(records):
    pages, crops = [], {}
    for i, name, source, group, raw, fields, extra in records:
        split = "warm" if i == 0 else "tune" if i < 3 else "test"
        image = Image.open(BytesIO(raw))
        w, h = image.size
        source_hash = sha256(raw).hexdigest()
        if w * h > 4_000_000 or max(w, h) > 4096:
            limit = min(2400, math.floor(math.sqrt(4_190_000 * max(w, h) / min(w, h))))
            image.thumbnail((limit, limit), Image.Resampling.LANCZOS)
            raw = encoded(image.convert("RGB"), "JPEG")
            image = Image.open(BytesIO(raw))
        page = save_asset("pages", name, raw, image)
        assert image.width * image.height <= 4_194_304 and max(image.size) <= 4096
        page.update(
            source=source,
            source_sha256=source_hash,
            source_width=w,
            source_height=h,
            group=group,
            split=split,
            boxes=[],
            **extra,
        )
        pages.append(page)
        for idx, (box, text) in enumerate(fields):
            x1, y1, x2, y2 = [
                round(max(0, min(a, b)) * c / b)
                for a, b, c in zip(box, (w, h) * 2, image.size * 2, strict=True)
            ]
            if x2 <= x1 or y2 <= y1 or not text.strip():
                continue
            line_id = f"{name}-{idx:03}"
            line = dict(id=line_id, box=[x1, y1, x2, y2], text=text, **workload(x2 - x1, y2 - y1))
            page["boxes"].append(line)
            # Do not count tiny, vertical or tall field annotations as horizontal line crops.
            if y2 - y1 < 8 or x2 - x1 < y2 - y1:
                continue
            crops.setdefault((split, source), []).append((page, line))
        page["nboxes"] = len(page["boxes"])
        page["width320"] = sum(b["width320"] for b in page["boxes"])
    return pages, crops


def sample_lines(crops):
    rows, seen = [], set()
    rng = random.Random(SEED)
    for split, counts in (("warm", (3, 3, 2, 2)), ("tune", (40, 40, 10, 5)), ("test", (450, 410, 100, 40))):
        for source, count in zip(("xfund", "sroie", "cord", "render"), counts, strict=True):
            candidates = crops[split, source]
            rng.shuffle(candidates)
            selected, decoded = [], {}
            for page, line in candidates:
                if page["id"] not in decoded:
                    decoded[page["id"]] = Image.open(ROOT / page["path"])
                image = decoded[page["id"]]
                roi = image.crop(line["box"]).convert("RGB")
                raw = encoded(roi, "PNG")
                digest = sha256(raw).digest()
                if digest in seen:
                    continue
                seen.add(digest)
                row = save_asset("lines", line["id"], raw, Image.open(BytesIO(raw)))
                width = line["width48"]
                bucket = next((f"w{cap}" for cap in [96, 192, 320, 640] if width <= cap), "w640plus")
                row.update(source=source, split=split, page=page["id"], group=bucket, **line)
                selected.append(row)
                if len(selected) == count:
                    break
            if len(selected) != count:
                raise ValueError((split, source, count, len(selected)))
            rows.extend(selected)
    rng.shuffle(rows)
    return rows


def dump(name, rows):
    assert len({x["id"] for x in rows}) == len({x["sha256"] for x in rows}) == len(rows)
    path = ROOT / f"{name}.jsonl"
    path.write_bytes(b"".join((json.dumps(x, ensure_ascii=False) + "\n").encode() for x in rows))
    print(
        name,
        sha256(path.read_bytes()).hexdigest(),
        Counter(x["split"] for x in rows),
        Counter(x["group"] for x in rows if x["split"] == "test"),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/msyh.ttc"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    for folder in ("pages", "lines"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    verify_sources(args.download)
    from itertools import chain

    pages, crops = freeze(chain(source_pages(), controls(args.font)))
    random.Random(SEED).shuffle(pages)
    dump("pages", pages)
    print({k: len(v) for k, v in crops.items()})
    dump("lines", sample_lines(crops))
