"""Score exported detections with COCOeval. Retain per-image mismatches at IoU .50."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path("artifacts/pylibs").resolve()))
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

parser = argparse.ArgumentParser()
parser.add_argument("runs", nargs="+", type=Path)
parser.add_argument("--annotations", default="artifacts/coco/annotations/instances_val2017.json")
parser.add_argument("--scale", type=float, default=1)
args = parser.parse_args()
truth = COCO(args.annotations)
categories = sorted(truth.getCatIds())
names = "AP AP50 AP75 APsmall APmedium APlarge AR1 AR10 AR100 ARsmall ARmedium ARlarge".split()


def score(run):
    image_ids, boxes = [], []
    with (run / "boxes.jsonl").open() as stream:
        for line in stream:
            item = json.loads(line)
            key = int(Path(item["File"]).stem)
            image_ids.append(key)
            for obj in item["Boxes"]:
                boxes.append(dict(image_id=key, category_id=categories[obj["ClassId"]],
                                  bbox=[obj[k] / args.scale for k in ("X", "Y", "Width", "Height")],
                                  score=obj["Confidence"]))
    expected = json.loads((run / "summary.json").read_bytes())["samples"]
    assert len(image_ids) == len(set(image_ids)) == expected
    evaluator = COCOeval(truth, truth.loadRes(boxes), "bbox")
    evaluator.params.imgIds = image_ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    stats = dict(zip(names, evaluator.stats.tolist()))
    counts = {image: np.zeros(3, dtype=int) for image in image_ids}
    for record in evaluator.evalImgs:
        if not record or record["aRng"] != evaluator.params.areaRng[0]:
            continue
        valid = ~record["dtIgnore"][0] & (np.array(record["dtScores"]) >= .25)
        matched = record["dtMatches"][0] > 0
        hits = int((valid & matched).sum())
        misses = int((record["gtIgnore"] == 0).sum()) - hits
        counts[record["image_id"]] += (hits, int(valid.sum()) - hits, misses)
    with (run / "iou50.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image_id", "tp", "fp", "fn"])
        writer.writerows((image, *data) for image, data in counts.items())
    tp, fp, fn = (int(x) for x in sum(counts.values()))
    stats.update(images=len(image_ids), predictions=len(boxes), tp=tp, fp=fp, fn=fn,
                 precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1))
    (run / "accuracy.json").write_text(json.dumps(stats, indent=2))
    print(run, stats, flush=True)


for folder in args.runs:
    score(folder)
