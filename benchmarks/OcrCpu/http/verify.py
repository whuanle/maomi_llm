"""Recompute HTTP round metrics and compare each successful response to the serial graph."""
import argparse
import collections
import csv
import json
import math
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "artifacts/ocr-cpu"
HTTP = ART / "http"


def jsonl(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines()]


def quantile(xs, p):
    if not xs:
        return ""
    return statistics.median(xs) if p == 50 else sorted(xs)[math.ceil(len(xs) * p / 100) - 1]


def verify(folder, boxes, lines, threshold):
    meta = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    args = meta["args"]
    records = jsonl(folder / "requests.jsonl")
    manifest = [r for r in jsonl(Path(args["manifest"])) if r["split"] == args["split"]]
    random.Random(20261222 + args["round"]).shuffle(manifest)
    expected = manifest[:args["limit"] or None] * args["cycles"]
    assert [(x["id"], x["sha256"]) for x in expected] == [(x["id"], x["sha256"]) for x in records]
    successes = [r for r in records if r["status"] == 200]
    errors = collections.Counter(str(r["status"]) for r in records)
    assert dict(errors) == summary["count"]
    assert len(successes) == summary["success"]
    box_count = 0
    compared = 0
    for r in successes:
        if args["mode"] == "line":
            continue
        det = [x.get("box", x) for x in r["output"]]
        if det != boxes[r["id"]]:
            raise ValueError(f"Box/order/score mismatch {folder} {r['id']}")
        box_count += len(det)
        if r["model"] == "v4" and lines:
            if [(x["text"], x["confidence"]) for x in r["output"]] != lines[r["id"]]:
                raise ValueError(f"Text/confidence mismatch {folder} {r['id']}")
            compared += len(det)
    wall = summary["wallSec"]
    data = dict(name=folder.name, mode=args["mode"], clients=args["clients"], threads=args["threads"],
                round=args["round"], requests=len(records), success=len(successes),
                rejected=errors["429"], expired=errors["504"], timeout=errors["timeout"],
                wallSec=wall, rate=len(successes) / wall, checkedBoxes=box_count, checkedLines=compared,
                meanCores=summary["cpuSec"] / wall, cpuMs=summary["cpuMs"],
                peakMiB=summary["rss"] / 2**20, endMiB=summary["rssEnd"] / 2**20,
                allocated=summary.get("allocated", ""), readySec=summary["readySec"], firstMs=summary["firstMs"])
    for key in ("ms", "queueMs"):
        values = [r[key] for r in successes if key in r]
        for p in (50, 95, 99):
            data[key + str(p)] = quantile(values, p)
    if threshold:
        small = [r for r in successes if r["boxes"] < threshold]
        large = [r for r in successes if r["boxes"] >= threshold]
        data.update(threshold=threshold, small=len(small), large=len(large),
                    smallP95=quantile([r["ms"] for r in small], 95),
                    largeP95=quantile([r["ms"] for r in large], 95),
                    pixelWaitP95=quantile([r["pixelWaitMs"] for r in successes if "pixelWaitMs" in r], 95),
                    peakPixels=summary["after"]["pixels"]["peak"],
                    reservedPeak=summary["after"].get("reservedPixels", {}).get("peak", ""),
                    chunks=sum(r.get("chunks", r["boxes"]) for r in successes),
                    reordered=sum(r.get("moved", 0) for r in successes))
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="*")
    parser.add_argument("--compare", action="store_true", help="Match all successful outputs within a mode and round")
    parser.add_argument("--serial", type=Path, help="Serial v4 full page rows.jsonl")
    parser.add_argument("--out", type=Path, default=HTTP / "web-results.csv")
    args = parser.parse_args()
    boxes = {r["id"]: [{k: b[k] for k in ("x", "y", "width", "height", "score")} for b in r["boxes"]]
             for r in jsonl(ART / "det/rows.jsonl")}
    lines = None
    if args.serial:
        lines = {r["id"]: [(b["text"], b["confidence"]) for b in r["boxes"]] for r in jsonl(args.serial)}
    folders = args.folders or [HTTP / ("web-detect" if version == "old" and i == 0 else
                                       f"web-{version}-c{c}-r{i}")
                               for version in ("old", "new")
                               for c in ((8,) if version == "old" else (1, 8, 32)) for i in range(3)]
    settings = [json.loads((f / "config.json").read_text(encoding="utf-8"))["args"] for f in folders]
    experiments = [a for a in settings if any(a.get(k) for k in
                   ("bucket_width", "chunk_lines", "large_lines", "pixel_limit"))]
    threshold = next((a["large_lines"] for a in experiments if a.get("large_lines")), 64) if experiments else 0
    results = [verify(f, boxes, lines, threshold) for f in folders]
    if args.compare:
        groups = {}
        matched = 0
        for folder, a in zip(folders, settings):
            key = a["mode"], a["round"]
            rows = jsonl(folder / "requests.jsonl")
            if any(r["status"] != 200 for r in rows):
                raise ValueError(f"Cannot verify failed responses in {folder}")
            if key in groups:
                for old, new in zip(jsonl(groups[key] / "requests.jsonl"), rows, strict=True):
                    if any(old[k] != new[k] for k in ("id", "sha256", "model", "output")):
                        raise ValueError(f"Output mismatch {groups[key]} vs {folder} at {new['id']}")
                    matched += new["boxes"]
            else:
                groups[key] = folder
        print("Exact matched boxes, text and confidence:", matched)
    with args.out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for r in results:
        print(r["name"], r["success"], "checked", r["checkedBoxes"], "boxes,", r["checkedLines"], "lines")
    if not args.folders:
        for c in (1, 8, 32):
            runs = [r for r in results if r["clients"] == c and r["name"].startswith("web-new")]
            print("clients", c)
            for key in ("rate", "ms50", "ms95", "ms99", "queueMs95", "cpuMs", "meanCores", "peakMiB"):
                values = [r[key] for r in runs]
                print(key, *(round(x, 3) for x in (min(values), statistics.median(values), max(values))))


if __name__ == "__main__":
    main()
