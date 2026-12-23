"""Score one complete OCR round by sample ID, optionally against a previous round."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3] / "artifacts/ocr-cpu/data"


def load(path, split=None):
    result = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        row = json.loads(line)
        if split is not None and row["split"] != split:
            continue
        if row["id"] in result:
            raise ValueError(f"Duplicate ID {row['id']} in {path}. Score each round separately.")
        result[row["id"]] = row
    if not result:
        raise ValueError(f"No records selected from {path}")
    return result


def edits(ref, pred):
    # Tuples retain total edits, substitutions, deletions and insertions.
    # For equal costs prefer the diagonal, then deletion, then insertion.
    prev = [(j, 0, 0, j) for j in range(len(pred) + 1)]
    for i, a in enumerate(ref, start=1):
        row = [(i, 0, i, 0)]
        for j, b in enumerate(pred, start=1):
            if a == b:
                row.append(prev[j - 1])
            else:
                diag, up, left = prev[j - 1], prev[j], row[-1]
                if diag[0] <= min(up[0], left[0]):
                    row.append((diag[0] + 1, diag[1] + 1, diag[2], diag[3]))
                elif up[0] <= left[0]:
                    row.append((up[0] + 1, up[1], up[2] + 1, up[3]))
                else:
                    row.append((left[0] + 1, left[1], left[2], left[3] + 1))
        prev = row
    return prev[-1]


def score_text(truth, pred):
    e, s, d, i = edits(truth, pred)
    data = Counter(
        lines=1,
        chars=len(truth),
        errors=e,
        substitutions=s,
        deletions=d,
        insertions=i,
        exact=int(truth == pred),
        empty=int(not pred),
    )
    # Lexical diagnostics, independent of semantic entity extraction.
    for key, pattern in (
        ("digits", r"\d+"),
        ("amount", r"(?<![\d.])\d+\.\d{2}(?!\d)"),
        ("date", r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"),
        ("longId", r"\d{5,}"),
    ):
        tokens = Counter(re.findall(pattern, truth))
        data[key] = tokens.total()
        data[key + "Hits"] = (tokens & Counter(re.findall(pattern, pred))).total()
    return data


def coords(box):
    return box["x"], box["y"], box["x"] + box["width"], box["y"] + box["height"]


def iou(a, b):
    dx = min(a[2], b[2]) - max(a[0], b[0])
    dy = min(a[3], b[3]) - max(a[1], b[1])
    if dx <= 0 or dy <= 0:
        return 0
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - dx * dy
    return dx * dy / union


def match(boxes, guesses):
    pairs = []
    for i, gt in enumerate(boxes):
        for j, guess in enumerate(guesses):
            overlap = iou(gt, guess)
            if overlap >= 0.5:
                pairs.append((-overlap, i, j))
    # Deterministic descending-IoU greedy, stable index tiebreak.
    matches, used = {}, set()
    total = 0.0
    for cost, i, j in sorted(pairs):
        if i not in matches and j not in used:
            matches[i] = j
            used.add(j)
            total -= cost
    return matches, total


def score_page(page, boxes, recognize):
    gt = page["boxes"]
    pairs, overlap = match([b["box"] for b in gt], [coords(b) for b in boxes])
    data = Counter(
        truth=len(gt),
        detections=len(boxes),
        matched=len(pairs),
        iouSum=overlap,
        missed=len(gt) - len(pairs),
        extra=len(boxes) - len(pairs),
    )
    # Upstream order is useful diagnostically, but not guaranteed to be reading order.
    seq = [pairs[k] for k in sorted(pairs)]
    data["orderPairs"] = len(seq) * (len(seq) - 1) // 2
    data["inversions"] = sum(x > y for i, x in enumerate(seq) for y in seq[i + 1 :])
    if recognize:
        for index, field in enumerate(gt):
            pred = boxes[pairs[index]]["text"] if index in pairs else ""
            data.update(score_text(field["text"], pred))
        # Each field must be present in a single recognized region, with token boundaries.
        for name in ("date", "total"):
            target = (page.get("keys") or {}).get(name)
            if target:
                data["receipt" + name.title()] += 1
                pattern = rf"(?<![\d.,]){re.escape(target)}(?![\d.,])"
                hit = any(re.search(pattern, b["text"]) for b in boxes)
                data["receipt" + name.title() + "Hits"] += int(hit)
    return data


def ratio(n, d):
    return n / d if d else None


def metrics(c):
    result = dict(c)
    if "truth" in c:
        result.update(
            precision=ratio(c["matched"], c["detections"]),
            recall=ratio(c["matched"], c["truth"]),
            f1=ratio(2 * c["matched"], c["truth"] + c["detections"]),
            meanMatchedIoU=ratio(c["iouSum"], c["matched"]),
            inversionRate=ratio(c["inversions"], c["orderPairs"]),
        )
    if "lines" in c:
        result.update(cer=ratio(c["errors"], c["chars"]), exactRate=ratio(c["exact"], c["lines"]))
    return result


def compare(a, b, mode):
    if a.get("error") or b.get("error"):
        return {"failedPair": 1}
    if mode == "line":
        return dict(
            textChanged=int(a["text"] != b["text"]), confidenceDelta=abs(a["confidence"] - b["confidence"])
        )
    old, new = a["boxes"], b["boxes"]
    x, y = [coords(box) for box in old], [coords(box) for box in new]
    stats = dict(
        countChanged=int(len(old) != len(new)),
        coordinatesChanged=int(x != y),
        reordered=int(x != y and Counter(x) == Counter(y)),
    )
    pairs, overlap = match(x, y)
    stats.update(matched=len(pairs), iouSum=overlap, unmatched=len(x) + len(y) - 2 * len(pairs))
    for name in ("score", "confidence") if mode == "page" else ("score",):
        stats[name + "Delta"] = max((abs(old[i][name] - new[j][name]) for i, j in pairs.items()), default=0.0)
    if mode == "page":
        stats["textChanged"] = int([b["text"] for b in old] != [b["text"] for b in new])
    return stats


def normalize(row, label, mode):
    """Accept Runner rows or a complete HTTP requests.jsonl round."""
    if "status" not in row:
        return row
    if row.get("sha256") != label["sha256"]:
        raise ValueError(f"HTTP source hash mismatch: {row['id']}")
    if row["status"] != 200 or row.get("error"):
        return {"error": row.get("error") or f"HTTP {row['status']}"}
    output = row["output"]
    if mode == "line":
        return dict(text=output["text"], confidence=output["confidence"])
    if row["boxes"] != len(output):
        raise ValueError(f"HTTP box count mismatch: {row['id']}")
    if mode == "page":
        output = [dict(line["box"], text=line["text"], confidence=line["confidence"]) for line in output]
    return dict(boxes=output)


def score(labels, rows, mode, reference=None):
    if rows.keys() - labels.keys():
        raise ValueError(f"Unknown or wrong split IDs {sorted(rows.keys() - labels.keys())[:3]}")
    if reference is not None and reference.keys() != labels.keys():
        raise ValueError("Reference must cover the entire selected split")
    groups = defaultdict(Counter)
    details = []
    comparison = Counter()
    for key, label in labels.items():
        row = normalize(rows.get(key, {"error": "Missing prediction"}), label, mode)
        failed = bool(row.get("error"))
        if mode == "line":
            counts = score_text(label["text"], "" if failed else row["text"])
        else:
            counts = score_page(label, [] if failed else row["boxes"], mode == "page")
        counts.update(samples=1, failed=int(failed))
        groups["source:" + label["source"]].update(counts)
        groups["group:" + label["group"]].update(counts)
        if mode == "line" or label["source"] == "sroie":
            groups["primary"].update(counts)
        details.append(dict(id=key, **counts))
        if reference is not None:
            diffs = compare(normalize(reference[key], label, mode), row, mode)
            details[-1]["comparison"] = diffs
            for name, value in diffs.items():
                if name.endswith("Delta"):
                    comparison[name] = max(comparison[name], value)
                else:
                    comparison[name] += value
    result = dict(
        mode=mode,
        samples=len(labels),
        failed=sum(d["failed"] for d in details),
        primary=metrics(groups.pop("primary", Counter())),
        groups={k: metrics(c) for k, c in groups.items()},
    )
    if reference is not None:
        result["comparison"] = dict(comparison)
        if mode != "line":
            result["comparison"]["meanMatchedIoU"] = ratio(comparison["iouSum"], comparison["matched"])
    return result, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("line", "page", "det"))
    parser.add_argument("rows", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    manifest = args.manifest or ROOT / ("lines.jsonl" if args.mode == "line" else "pages.jsonl")
    truth = load(manifest, args.split)
    reference = load(args.reference) if args.reference else None
    result, details = score(truth, load(args.rows), args.mode, reference)
    doc = dict(
        **result,
        rows=str(args.rows),
        manifest=str(manifest),
        split=args.split,
        reference=str(args.reference) if args.reference else None,
    )
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "accuracy.json").write_text(json.dumps(doc, indent=2, allow_nan=False), encoding="utf8")
        (args.out / "accuracy.jsonl").write_text(
            "".join(json.dumps(d, allow_nan=False) + "\n" for d in details), encoding="utf8"
        )
        doc.pop("groups")
    print(json.dumps(doc, allow_nan=False))
    if result["failed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
