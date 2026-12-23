"""Compare already-NMS'd predictions within each class. Score labels separately with COCOeval."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def array(boxes):
    return np.array([[box[key] for key in ("ClassId", "Confidence", "X", "Y", "Width", "Height")]
                     for box in boxes], dtype=np.float64).reshape(-1, 6)


def pairs(left, right):
    a = left[:, None, 2:]
    b = right[None, :, 2:]
    size = np.minimum(a[..., :2] + a[..., 2:], b[..., :2] + b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    both = np.maximum(size, 0).prod(axis=2)
    union = a[..., 2:].prod(axis=2) + b[..., 2:].prod(axis=2) - both
    score = both / np.maximum(union, 1e-12)
    first, second = np.where((left[:, None, 0] == right[None, :, 0]) & (score >= .5))
    used_left, used_right = set(), set()
    matches = []
    for k in np.argsort(-score[first, second], kind="stable"):
        i, j = first[k], second[k]
        if i not in used_left and j not in used_right:
            used_left.add(i)
            used_right.add(j)
            matches.append((i, j, score[i, j]))
    return matches, sorted(set(range(len(left))) - used_left), sorted(set(range(len(right))) - used_right)


def compare(base, current, output):
    output.mkdir(exist_ok=True, parents=True)
    totals = {limit: dict(images=0, count_changes=0, unmatched_old=0, unmatched_new=0,
                          matched=0, min_iou=1., max_xywh=0., max_confidence=0., mean_iou=0.)
              for limit in (.001, .25)}
    with (base / "boxes.jsonl").open() as old, (current / "boxes.jsonl").open() as new, \
            (output / "differences.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "threshold", "old", "new", "matched", "min_iou",
                         "max_xywh", "max_confidence", "removed", "added"])
        for previous, updated in zip(old, new, strict=True):
            a, b = json.loads(previous), json.loads(updated)
            if a["File"] != b["File"]:
                raise ValueError("The two sets must use the same image order.")
            x, y = array(a["Boxes"]), array(b["Boxes"])
            for limit, stats in totals.items():
                left, right = x[x[:, 1] >= limit], y[y[:, 1] >= limit]
                matches, removed, added = pairs(left, right)
                stats["images"] += 1
                stats["count_changes"] += int(len(left) != len(right))
                stats["unmatched_old"] += len(removed)
                stats["unmatched_new"] += len(added)
                stats["matched"] += len(matches)
                overlap, coord, conf = 1., 0., 0.
                if matches:
                    i, j, iou = zip(*matches)
                    diff = np.abs(left[list(i)] - right[list(j)])
                    overlap, coord, conf = min(iou), diff[:, 2:].max(), diff[:, 1].max()
                    stats["mean_iou"] += sum(iou)
                    stats["min_iou"] = min(stats["min_iou"], overlap)
                    stats["max_xywh"] = max(stats["max_xywh"], coord)
                    stats["max_confidence"] = max(stats["max_confidence"], conf)
                writer.writerow([a["File"], limit, len(left), len(right), len(matches), overlap, coord, conf,
                                 json.dumps(left[removed].tolist()), json.dumps(right[added].tolist())])
    for stats in totals.values():
        stats["mean_iou"] /= max(stats["matched"], 1)
    (output / "summary.json").write_text(json.dumps(totals, indent=2))
    print(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.base, args.current, args.output)
