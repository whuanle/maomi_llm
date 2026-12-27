"""Check full OCR tensors on a separate untimed pass and all timed COCO boxes."""
import csv
import hashlib
import json
import shutil
import sys

import numpy as np

from matrix import BENCH, HERE, LAB

sys.path.insert(0, str(BENCH / "VisionCpu"))
from compare_boxes import compare


def rows(folder):
    return [json.loads(line)["id"] for line in (folder / "rows.jsonl").read_bytes().splitlines()]


def verify(mode):
    folder = LAB / mode
    engines = ["maomi", "jit", "ort", "ov", "paddle"]
    for turn in range(4):
        names = rows(folder / f"stock-{turn}")
        if len(names) != len(set(names)) or len(names) != (1000 if mode == "rec" else 100):
            raise ValueError(mode)
        for engine in engines:
            if names != rows(folder / f"{engine}-{turn}"):
                raise ValueError((mode, engine, turn))
    metrics = {e: dict(identical=0, max_abs=0., abs_sum=0., changed=0) for e in engines}
    hashes = {}
    if mode == "rec":
        with (BENCH / "OcrCpu/recognition/probabilities.csv").open() as file:
            hashes = {r["id"]: r["sha256"] for r in csv.DictReader(file)}
    elements = 0
    frozen = 0
    for i, name in enumerate(names):
        path = f"output/{i:06d}.bin"
        actual = np.fromfile(folder / "stock-3" / path, "<f4")
        if actual.size != (265000 if mode == "rec" else 409600) or not np.isfinite(actual).all():
            raise ValueError(name)
        if mode == "rec":
            frozen += int(hashlib.sha256(actual).hexdigest() == hashes[name])
        elements += actual.size
        for engine in engines:
            other = np.fromfile(folder / f"{engine}-3" / path, "<f4")
            if other.shape != actual.shape or not np.isfinite(other).all():
                raise ValueError((engine, name))
            stats = metrics[engine]
            diff = np.abs(other - actual)
            stats["identical"] += int(np.array_equal(actual, other))
            stats["max_abs"] = max(stats["max_abs"], float(diff.max()))
            stats["abs_sum"] += float(diff.sum(dtype=np.float64))
            if mode == "rec":
                def decode(x):
                    ids = x.reshape(40, 6625).argmax(axis=1)
                    return ids[(ids != 0) & np.r_[True, ids[1:] != ids[:-1]]]
                stats["changed"] += int(not np.array_equal(decode(actual), decode(other)))
            else:
                stats["changed"] += int(np.count_nonzero((actual >= .2) != (other >= .2)))
    for stats in metrics.values():
        stats["mean_abs"] = stats.pop("abs_sum") / elements
    return dict(samples=len(names), elements=elements, frozen_rec_sha256=frozen, vs_stock=metrics)


if __name__ == "__main__":
    result = {}
    shutil.copyfile(LAB / "raw/raw-accept.csv", HERE / "raw-checks.csv")
    for turn in range(3):
        folder = LAB / "yolo"
        dest = folder / f"check-{turn}"
        compare(folder / f"ort-{turn}", folder / f"managed-{turn}", dest)
        result[f"yolo-{turn}"] = json.loads((dest / "summary.json").read_bytes())["0.25"]
    for task in ("rec", "det"):
        result[task] = verify(task)
    (HERE / "vision-checks.json").write_text(json.dumps(result, indent=2) + "\n")
