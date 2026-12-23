"""Freeze Total-Text Test and independent Train warm-ups. Run with --download on first use."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from threading import local
import time

from PIL import Image, __version__ as pillow_version
import requests

ROOT = Path("G:/ocr-six/total")
SOURCE = "https://www.modelscope.cn/datasets/Voxel51/Total-Text-Dataset"
API = "https://www.modelscope.cn/api/v1/datasets/Voxel51/Total-Text-Dataset/repo/"
REV = "80d1d21080decfd7c99178a017de147220ce7525"
SAMPLES = "04c302f2abec39366c3720839f07bd62a7cdd0fa9ec5b39718afe6a68e542de3"
IMAGES = "c4a9a3d2d750f08829ed10dff1473fc23cba3c1e2a7f9cc4f99335d644dd2f49"
SEED = 6606
LOCAL = local()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fetch(name):
    dst = ROOT / name
    if dst.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    for attempt in range(4):
        try:
            r = LOCAL.session.get(API, params={"FilePath": name, "Revision": REV}, timeout=25)
            r.raise_for_status()
            if name.endswith(".jpg") and not r.content.startswith(b"\xff\xd8"):
                raise ValueError(f"Expected a JPEG for {name}")
            if name == "samples.json" and sha256(r.content).hexdigest() != SAMPLES:
                raise ValueError("Unexpected samples.json content")
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.replace(dst)
            return
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def select(download):
    manifest = ROOT / "samples.json"
    if download:
        fetch("samples.json")
    if digest(manifest) != SAMPLES:
        raise ValueError("Annotation digest changed")
    rows = json.loads(manifest.read_bytes())["samples"]
    warm = random.Random(SEED).sample([s for s in rows if s["tags"] == ["Train"]], 5)
    selected = warm + [s for s in rows if s["tags"] == ["Test"]]
    paths = [s["filepath"] for s in selected]
    if len(paths) != 305 or len(set(paths)) != 305:
        raise ValueError("Unexpected source split")
    if download:
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(fetch, paths))
    inventory = "".join(f"{p.name} {digest(p)}\n" for p in sorted(ROOT / x for x in paths))
    if sha256(inventory.encode()).hexdigest() != IMAGES:
        raise ValueError("Source image digest changed")
    (ROOT / "images.sha256").write_bytes(inventory.encode())
    return selected


def freeze(sample):
    src = ROOT / sample["filepath"]
    uid = "total-" + src.stem
    split = "test" if sample["tags"] == ["Test"] else "warm"
    with Image.open(src) as im:
        w, h = im.size
        orientation = im.getexif().get(274, 1)
        image = im.convert("RGB")
    # Keep encoded raster coordinates. Drop orientation tags when a decoder
    # might otherwise rotate the raster away from the reference polygons.
    scale = min(1, 2400 / max(w, h), math.sqrt(4_000_000 / (w * h)))
    path = src
    if scale < 1:
        image = image.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        path = ROOT / "pages" / (uid + ".jpg")
        image.save(path, quality=95)
        with Image.open(path) as decoded:
            image = decoded.convert("RGB")
    elif orientation not in (None, 1):
        path = ROOT / "pages" / (uid + ".png")
        image.save(path)
    labels = sample.get("ground_truth_polylines")
    page = dict(id=uid, path=path.relative_to(ROOT).as_posix(), sha256=digest(path),
                source_sha256=digest(src), source_width=w, source_height=h,
                source="Total-Text", source_path=sample["filepath"], upstream=sample["tags"][0].lower(),
                group="scene", split=split, width=image.width, height=image.height,
                format="PNG" if path.suffix == ".png" else "JPEG", boxes=[],
                annotation_available=labels is not None)
    lines = []
    for i, ann in enumerate(labels["polylines"] if labels else []):
        # Voxel51 stores normalized vertices rounded to two decimal places.
        points, = ann["points"]
        poly = [[round(x * image.width, 6), round(y * image.height, 6)] for x, y in points]
        xs, ys = zip(*poly)
        box = [max(0, math.floor(min(xs))), max(0, math.floor(min(ys))),
               min(image.width, math.ceil(max(xs))), min(image.height, math.ceil(max(ys)))]
        cw, ch = box[2] - box[0], box[3] - box[1]
        text = ann["label"]
        ignore = text.strip() in ("", "#", "###", "no_label") or len(set(zip(xs, ys))) < 3 or min(cw, ch) <= 0
        width = math.ceil(cw * 48 / ch) if min(cw, ch) > 0 else 0
        item = dict(id=f"{uid}-{i:03}", box=box, polygon=poly, text=text, ignore=ignore,
                    width48=width, width320=min(width, 320))
        page["boxes"].append(item)
        if ignore:
            continue
        bucket = next((f"w{k}" for k in (96, 192, 320, 640) if width <= k), "w640plus")
        dst = ROOT / "lines" / (item["id"] + ".png")
        image.crop(box).save(dst)
        lines.append(dict(**item, page=uid, path=dst.relative_to(ROOT).as_posix(), width=cw, height=ch,
                          format="PNG", sha256=digest(dst), split=split, source=page["source"],
                          upstream=page["upstream"], group=bucket))
    page.update(nboxes=len(page["boxes"]), width320=sum(x["width320"] for x in lines))
    return page, lines


def write(name, rows):
    if len({x["id"] for x in rows}) != len(rows):
        raise ValueError("Duplicate ID")
    sets = [{r["sha256"] for r in rows if r["split"] == split} for split in ("warm", "test")]
    if sets[0] & sets[1]:
        raise ValueError("Train warm-up overlaps Test")
    random.Random(SEED).shuffle(rows)
    path = ROOT / (name + ".jsonl")
    path.write_bytes("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows).encode())
    return dict(sha256=digest(path), test=sum(x["split"] == "test" for x in rows),
                warm=sum(x["split"] == "warm" for x in rows), distinct_test=len(sets[1]))


def main(download):
    for folder in ("pages", "lines"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    pages, warm, lines = [], [], []
    for sample in select(download):
        page, crops = freeze(sample)
        pages.append(page)
        (warm if page["split"] == "warm" else lines).extend(crops)
    lines.extend(random.Random(SEED).sample(warm, 12))
    test = [p for p in pages if p["split"] == "test"]
    meta = dict(
        upstream="https://github.com/cs-chan/Total-Text-Dataset", mirror=SOURCE,
        api=API, revision=REV, samples_sha256=SAMPLES, images_sha256=IMAGES, seed=SEED,
        pillow=pillow_version, pages=write("pages", pages), lines=write("lines", lines),
        annotation_missing=[p["id"] for p in test if not p["annotation_available"]],
        annotations=sum(p["nboxes"] for p in test),
        ignored=sum(b["ignore"] for p in test for b in p["boxes"]),
        resized=sum(p["source_width"] != p["width"] for p in test),
        description=[
            "All 300 Test images. Warm-up uses 5 independent Train images and 12 Train crops.",
            "ModelScope Voxel51 mirror. Polygon vertices rounded to 0.01 in normalized coordinates.",
            "Exclude missing annotations from scoring, retain the pages for throughput.",
            "Ignore #, ###, no_label, empty or degenerate regions. Crop every other word tightly by its axis-aligned bounds.",
            "Raster coordinates. Lanczos at most 2400 px and 4 MP, JPEG quality 95 when resized.",
            "Original image bytes are retained under data/data_0. Preserve dataset licensing and attribution."
        ])
    (ROOT / "source.json").write_bytes(json.dumps(meta, indent=2, ensure_ascii=False).encode())
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    main(parser.parse_args().download)
