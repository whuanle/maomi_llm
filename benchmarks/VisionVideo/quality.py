"""Match sampled person predictions to visible MOT17 pedestrians on the original display."""
from pathlib import Path
import argparse
import csv
import json
from collections import defaultdict


def iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right = min(a[0] + a[2], b[0] + b[2])
    bottom = min(a[1] + a[3], b[1] + b[3])
    area = max(0, right - left) * max(0, bottom - top)
    return area / max(1, a[2] * a[3] + b[2] * b[3] - area)


def score(run, labels):
    rows = list(csv.DictReader((run / "frames-0.csv").open()))
    frames = {int(row["sequence"]) for row in rows if row["event"] == "Frame"}
    truth, pred = defaultdict(list), defaultdict(list)
    for row in csv.reader(labels.open()):
        if int(row[0]) in frames and int(row[6]) == 1 and int(row[7]) == 1:
            x, y, w, h = map(float, row[2:6])
            truth[int(row[0])].append((x - 1, y - 1, w, h))
    for row in csv.DictReader((run / "boxes-0.csv").open()):
        if row["class"] == "0":
            rect = tuple(float(row[k]) for k in ("x", "y", "width", "height"))
            pred[int(row["sequence"])].append((float(row["confidence"]), rect))
    output = []
    for frame in sorted(frames):
        available = truth[frame].copy()
        matches = small = 0
        for _, rect in sorted(pred[frame], reverse=True):
            if not available:
                break
            best = max(available, key=lambda box: iou(box, rect))
            if iou(rect, best) >= 0.5:
                matches += 1
                small += int(best[2] * best[3] < 32 * 32)
                available.remove(best)
        output.append(dict(sequence=frame, labels=len(truth[frame]), detections=len(pred[frame]),
                           matched=matches, small_matched=small,
                           small_labels=sum(box[2] * box[3] < 32 * 32 for box in truth[frame])))
    totals = {key: sum(item[key] for item in output) for key in output[0] if key != "sequence"}
    totals.update(recall=totals["matched"] / max(1, totals["labels"]),
                  precision=totals["matched"] / max(1, totals["detections"]))
    return dict(run=str(run), totals=totals, frames=output)


def compare(baseline, candidate):
    """Pair the same frame and detection in output order. Fail on a changed key or count."""
    from summarize import read_csv

    def frames(root):
        return [(row["epoch"], row["sequence"], row["pts"], row["boxes"])
                for row in read_csv(root / "frames-0.csv") if row["event"] == "Frame"]

    def boxes(root):
        for row in read_csv(root / "boxes-0.csv"):
            key = row["epoch"], row["sequence"], row["class"]
            rect = tuple(float(row[k]) for k in ("x", "y", "width", "height"))
            yield key, float(row["confidence"]), rect

    for report in sorted(baseline.rglob("summary.json")):
        original = report.parent
        source = original.parent.name
        updated, = (candidate / source).glob("*/summary.json")
        trial = updated.parent
        expected = frames(original)
        if frames(trial) != expected:
            raise ValueError(f"Frame, PTS or box count mismatch at {source}")
        count = 0
        max_coord = max_confidence = 0
        min_iou = 1
        for before, after in zip(boxes(original), boxes(trial), strict=True):
            key, score_a, rect_a = before
            current_key, score_b, rect_b = after
            if key != current_key:
                raise ValueError(f"Frame or class changed in {source}, {key} -> {current_key}")
            count += 1
            max_coord = max(max_coord, *(abs(a - b) for a, b in zip(rect_a, rect_b)))
            max_confidence = max(max_confidence, abs(score_a - score_b))
            min_iou = min(min_iou, iou(rect_a, rect_b))
        if count != sum(int(row[3]) for row in expected):
            raise ValueError(f"Missing boxes in {source}")
        yield dict(source=source, frames=len(expected), boxes=count, max_coord_px=max_coord,
                   max_confidence=max_confidence, min_iou=min_iou)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--compare", type=Path, help="Compare output order, boxes and PTS against this candidate")
    args = parser.parse_args()
    if args.compare:
        import sys
        records = list(compare(args.root, args.compare))
        writer = csv.DictWriter(sys.stdout, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
        sys.exit(0)
    output = []
    for summary in sorted(args.root.rglob("summary.json")):
        run = summary.parent
        clip = Path(json.loads(summary.read_text())["Parameters"]["--input"])
        if not clip.name.startswith("MOT17-") or not (run / "boxes-0.csv").exists():
            continue
        label_file = clip.parent / (clip.stem.split("-SDP")[0] + "-SDP.gt.txt")
        if label_file.exists() and clip.stem.endswith(("-SDP", "-1080p")):
            output.append(score(run, label_file))
    (args.root / "quality.json").write_text(json.dumps(output, indent=2))
    for item in output:
        print(item["run"], item["totals"])
