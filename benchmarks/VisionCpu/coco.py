"""Freeze the official COCO 2017 validation split, with individual licenses and hashes."""
import csv
import hashlib
import json
from pathlib import Path
import random
import time
import zipfile
import requests

root = Path("artifacts/coco")
mirror = "https://modelscope.oss-cn-beijing.aliyuncs.com/open_data/coco2017/"
archives = {"annotations_trainval2017.zip": "f4bbac642086de4f52a3fdda2de5fa2c",
            "val2017.zip": "442b8da7639aecaf257c1dceb8ba8c80"}


def fetch(name):
    path = root / name
    for attempt in range(6):
        start = path.stat().st_size if path.exists() else 0
        if start and zipfile.is_zipfile(path):
            break
        try:
            with requests.get(mirror + name, headers={"Range": f"bytes={start}-"},
                              stream=True, timeout=45) as response:
                response.raise_for_status()
                with path.open("ab" if response.status_code == 206 else "wb") as stream:
                    for chunk in response.iter_content(128 * 1024):
                        stream.write(chunk)
        except requests.RequestException as error:
            print(name, type(error).__name__, flush=True)
            time.sleep(2 + attempt)
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "md5").hexdigest()
    if actual != archives[name]:
        raise ValueError((name, actual))
    with zipfile.ZipFile(path) as source:
        for item in source.namelist():
            if item == "annotations/instances_val2017.json" or item.startswith("val2017/"):
                source.extract(item, root)


def manifest():
    labels = json.loads((root / "annotations/instances_val2017.json").read_bytes())
    images = sorted(labels["images"], key=lambda x: x["id"])
    assert len(images) == 5000
    licenses = {item["id"]: item["url"] for item in labels["licenses"]}
    annotations = {item["id"]: [] for item in images}
    for obj in labels["annotations"]:
        annotations[obj["image_id"]].append(obj["id"])
    random.Random(20261223).shuffle(images)
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["id", "file", "width", "height", "license", "source", "sha256", "split", "annotation_ids"])
        for i, image in enumerate(images):
            path = root / "val2017" / image["file_name"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            writer.writerow([image["id"], path, image["width"], image["height"],
                             licenses[image["license"]], image["coco_url"], digest,
                             "tune" if i < 100 else "test", " ".join(map(str, annotations[image["id"]]))])
    for turn in range(3):
        test = images[100:1100]
        random.Random(20261223 + turn).shuffle(test)
        for name, items in [("warm", images[:8]), ("tune", images[:100]), ("test", test), ("all", images)]:
            (root / f"{name}{turn}.txt").write_text("".join(x["file_name"] + "\n" for x in items))


if __name__ == "__main__":
    root.mkdir(parents=True, exist_ok=True)
    for archive in archives:
        fetch(archive)
    manifest()
