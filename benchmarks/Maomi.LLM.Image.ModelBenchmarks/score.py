"""Score the paired model benchmark, using only the Python standard library."""
import csv
import json
import statistics as st
import sys
from pathlib import Path

root = Path(sys.argv[1])
reports = root / "reports"
groups = ("yolo-native", "yolo-2", "yolo-4", "ocr-native", "ocr-large")
hosts = [h for h in ("intel", "amd") if (reports / f"{h}-yolo-2-full-0.json").exists()]
if not hosts:
    raise SystemExit("No benchmark reports found.")


def iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    intersection = max(0, min(x + w, u + s) - max(x, u)) * max(0, min(y + h, v + t) - max(y, v))
    return intersection / (w * h + s * t - intersection) if intersection else 0


def detection(group, rows):
    matched = set()
    labels = predictions = 0
    for row in rows:
        name = row["Id"]
        ref = (root / "images" / group / (name + ".txt")).read_text().splitlines()
        boxes = [list(map(float, line.split())) for line in ref if line.strip()]
        labels += len(boxes)
        for pred in sorted(row["Prediction"]["Boxes"], key=lambda b: -b["Confidence"]):
            predictions += 1
            pos = [pred[k] for k in ("X", "Y", "Width", "Height")]
            candidates = [(iou(pos, b[1:]), i) for i, b in enumerate(boxes)
                          if b[0] == pred["ClassId"] and (name, i) not in matched]
            overlap, index = max(candidates, default=(0, -1))
            if overlap >= .5:
                matched.add((name, index))
    tp = len(matched)
    return matched, [labels, tp, predictions - tp, labels - tp, 100 * tp / max(1, predictions),
                     100 * tp / labels, 200 * tp / (predictions + labels)]


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, u in enumerate(a, 1):
        curr = [i]
        for j, v in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[-1] + 1, prev[j-1] + (u != v)))
        prev = curr
    return prev[-1]


def recognition(group, rows):
    exact = set()
    chars = edits = 0
    for row in rows:
        name = row["Id"]
        text = (root / "images" / group / (name + ".txt")).read_text(encoding="utf-8")
        pred = row["Prediction"]["Text"]
        chars += len(text)
        edits += distance(text, pred)
        if pred == text:
            exact.add(name)
    return exact, [len(rows), len(exact), 100 * len(exact) / len(rows), chars, edits, 100 * edits / chars]


def write(name, header, rows):
    with (root / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        for row in rows:
            writer.writerow([round(v, 4) if isinstance(v, float) else v for v in row])


performance, yolo, ocr, changes, lines = [], [], [], [], []
for host in hosts:
    for group in groups:
        modes = {}
        for mode in ("full", "scaled"):
            trials = [json.loads((reports / f"{host}-{group}-{mode}-{i}.json").read_text(encoding="utf-8"))
                      for i in range(4)]
            rows = trials[0]["Results"]
            assert len(rows) == len(list((root / "images" / group).glob("*.txt")))
            assert len({r["Id"] for r in rows}) == len(rows)
            assert all(t["Count"] == len(rows) and t["Mode"] == mode for t in trials)
            assert all(t["Scaled"] == trials[0]["Scaled"] for t in trials)
            score = detection if group.startswith("yolo") else recognition
            matched, metrics = score(group, rows)
            for t in trials[1:]:
                assert score(group, t["Results"]) == (matched, metrics), (host, group, mode)
            (yolo if group.startswith("yolo") else ocr).append([host, group, mode, *metrics])
            rate = st.median(t["ImagesPerSecond"] for t in trials)
            modes[mode] = (matched, rows, rate)
            times = sorted(v["Ms"] for t in trials for v in t["Results"])
            perf = [len(rows), trials[0]["Scaled"], rate, 100 * (rate / modes["full"][2] - 1),
                    st.median(times), times[(len(times)*95-1)//100],
                    st.median(v["Prediction"]["InputMs"] for t in trials for v in t["Results"]),
                    st.median(t["PeakWorkingSet"] for t in trials) / 2**20,
                    st.median(t["AllocatedBytesPerImage"] for t in trials)]
            performance.append([host, group, mode, *perf])
        a, b = modes["full"][0], modes["scaled"][0]
        changes.append([host, group, len(a-b), len(b-a)])
        if group.startswith("ocr"):
            for x, y in zip(modes["full"][1], modes["scaled"][1]):
                assert x["Id"] == y["Id"]
                text = (root / "images" / group / (x["Id"] + ".txt")).read_text(encoding="utf-8")
                lines.append([host, group, x["Id"], text, x["Prediction"]["Text"], y["Prediction"]["Text"]])

write("performance.csv", "host group mode count scaled ips gain_pct p50_ms p95_ms input_p50_ms peak_MiB alloc_B_image", performance)
write("yolo.csv", "host group mode boxes TP FP FN precision_pct recall_pct F1_pct", yolo)
write("ocr.csv", "host group mode lines exact accuracy_pct characters edits CER_pct", ocr)
write("changed.csv", "host group full_only_correct scaled_only_correct", changes)
write("text.csv", "host group id reference full scaled", lines)
