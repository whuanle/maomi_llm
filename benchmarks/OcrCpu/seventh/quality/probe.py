"""Offline, source-page-grouped orientation experiment. Not on the product path."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.score import edits, load

DATA = Path("G:/ocr-six")
OUT = Path("G:/ocr-seven/quality")
SIZES = {"rctw": 1124, "total": 2120}
GROUPS = {
    "rotate": {"ccw", "cw"},
    "stack": {"stack"},
    "deskew": {"deskew"},
    "all": {"ccw", "cw", "stack", "deskew"},
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def partition(dataset, page):
    # No neighboring crops from one page may appear in both splits.
    return "dev" if int(sha(f"ocr7/{dataset}/{page}".encode())[:8], 16) % 3 == 0 else "holdout"


def upright_strip(gray, image):
    """Lay out square upright glyphs that were stacked from top to bottom."""
    import cv2
    import numpy as np
    h, w = gray.shape
    count = min(32, max(2, round(h / w)))
    pitch = h / count
    # Favor low-contrast horizontal cuts near the estimated character boundaries.
    gradient = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0)).mean(axis=1)
    gradient /= max(1., float(gradient.mean()))
    boundaries = [0]
    for i in range(1, count):
        center = i * pitch
        search = np.arange(math.ceil(center - .23 * pitch), math.floor(center + .23 * pitch) + 1)
        costs = gradient[search] + 4 * ((search - center) / pitch) ** 2
        boundaries.append(int(search[costs.argmin()]))
    boundaries.append(h)
    # Normalize each tile independently to keep all rows, including edge pixels.
    side = min(w, 96)
    return np.concatenate([cv2.resize(image[a:b], (side, side), interpolation=cv2.INTER_LINEAR)
                           for a, b in zip(boundaries, boundaries[1:])], axis=1)


def align_edges(gray, image):
    """Estimate crop orientation from edge locations, then rotate and trim."""
    import cv2
    import numpy as np
    h, w = gray.shape
    ratio = min(1., 400. / max(w, h))
    reduced = cv2.resize(gray, (max(2, round(w * ratio)), max(2, round(h * ratio))),
                         interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(cv2.GaussianBlur(reduced, (3, 3), 0), 32, 96)
    y, x = np.nonzero(edges)
    if len(x) < 22:
        return None
    x = (x + .5) * (w / reduced.shape[1]) - .5
    y = (y + .5) * (h / reduced.shape[0]) - .5
    # First principal axis. The anisotropy check suppresses round or noisy shapes.
    xx, xy, yy = np.cov(x, y).flat[[0, 1, 3]]
    if math.hypot(xx - yy, 2 * xy) < .34 * (xx + yy):
        return None
    angle = .5 * math.degrees(math.atan2(2 * xy, xx - yy))
    if not 5 <= abs(angle) <= 80:
        return None
    matrix = cv2.getRotationMatrix2D((0., 0.), angle, 1.)
    points = np.vstack((x, y))
    transformed = matrix[:, :2] @ points
    low, high = np.quantile(transformed, [.005, .995], axis=1)
    # Restore a narrow margin for strokes missed by edge thresholding.
    border = max(2, .065 * (high[1] - low[1]))
    size = np.ceil(high - low + 2 * border + 1).astype(int)
    matrix[:, 2] = border - low
    rim = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    color = tuple(map(float, np.median(rim, axis=0)))
    return cv2.warpAffine(image, matrix, tuple(size), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=color)


def variants(image):
    import cv2
    h, w = image.shape[:2]
    if min(w, h) < 4:
        return
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if h >= 1.2 * w:
        yield "ccw", cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        yield "cw", cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if h >= 1.6 * w:
        yield "stack", upright_strip(gray, image)
    if max(w, h) <= 8 * min(w, h):
        tilted = align_edges(gray, image)
        if tilted is not None:
            yield "deskew", tilted


def prepare():
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    out = OUT / "images"
    if (OUT / "crop/rows.jsonl").exists():
        raise FileExistsError("Results already exist. Use a new output directory.")
    out.mkdir(exist_ok=True, parents=True)
    warm, tests = [], []
    index = {}
    counts = Counter()
    for dataset, size in SIZES.items():
        base = DATA / dataset
        for uid, row in load(base / "lines.jsonl").items():
            src = base / row["path"]
            raw = src.read_bytes()
            if sha(raw) != row["sha256"]:
                raise ValueError(f"Image digest mismatch: {uid}")
            if row["split"] == "warm":
                warm.append(dict(id="warm-" + dataset + "-" + uid, split="warm",
                                 path=str(src.resolve()), sha256=sha(raw)))
                continue
            if row["split"] != "test":
                continue
            if uid in index:
                raise ValueError(f"Duplicate identifier: {uid}")
            info = dict(dataset=dataset, part=partition(dataset, row["page"]),
                        sha256=sha(raw), candidates={})
            index[uid] = info
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(uid)
            # variants has no access to annotation metadata, language or prediction.
            for op, transformed in variants(image):
                cid = uid + "--" + op
                dst = out / (cid + ".png")
                success, encoded = cv2.imencode(".png", transformed)
                if not success:
                    raise ValueError(cid)
                dst.write_bytes(encoded.tobytes())
                tests.append(dict(id=cid, split="test", path=dst.relative_to(OUT).as_posix(),
                                  sha256=sha(encoded), width=transformed.shape[1], height=transformed.shape[0]))
                info["candidates"][op] = cid
                counts[dataset, op] += 1
        if sum(x["dataset"] == dataset for x in index.values()) != size:
            raise ValueError(f"Wrong source count: {dataset}")
    if not warm or not tests or {x["sha256"] for x in warm} & {x["sha256"] for x in tests}:
        raise ValueError("Missing split or overlap")
    (OUT / "candidates.jsonl").write_bytes(b"".join((json.dumps(x) + "\n").encode() for x in warm + tests))
    (OUT / "index.json").write_bytes(json.dumps(index, indent=1).encode())
    print(f"{len(index)} originals, {len(tests)} variants, {len(warm)} warm", counts)


def decode(pred):
    if pred.get("error") is not None:
        raise ValueError(pred["id"])
    text = pred["text"] or ""
    confidence = float(pred["confidence"] or 0.) if text else 0.
    if not math.isfinite(confidence) or not 0 <= confidence <= 1.00001:
        raise ValueError(pred["id"])
    return text, confidence


def choose(baseline, candidates, allowed, policy):
    """Apply preselected thresholds to model output only. Return operation and retry count."""
    ceiling, minimum, gain = policy
    text, base = baseline
    if base >= ceiling:
        return "original", 0
    winner, best, calls = "original", -1., 0
    for op, (value, confidence) in candidates.items():
        if op not in allowed:
            continue
        calls += 1
        if confidence < minimum or confidence < base + gain:
            continue
        length = len(value.strip())
        if length < 2 or length + 1 < len(text.strip()):
            continue
        # Prefer a complete string to a high-confidence one-character fragment.
        score = confidence + min(6, length) * .017
        if score > best:
            best, winner = score, op
    return winner, calls


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def metrics(records, allowed, policy):
    totals = Counter()
    for uid, original, choices, costs in records:
        op, calls = choose(original, choices, allowed, policy)
        n, nc, equal, empty = costs[op]
        _, old, was_equal, _ = costs["original"]
        totals.update(chars=n, edits=nc, exact=equal, empty=empty, corrected=equal and not was_equal,
                      lost=was_equal and not equal, improved=nc < old, worse=nc > old, rerun=bool(calls),
                      extra_calls=calls, accepted=op != "original")
    count = len(records)
    return dict(count=count, **totals, cer=totals["edits"] * 100. / totals["chars"],
                exact_pct=totals["exact"] * 100. / count, call_multiplier=1 + totals["extra_calls"] / count)


def tune(dev, allowed):
    """Do not lower the total number of exact matches on development pages."""
    disabled = (0., 1., 1.)
    baseline = metrics(dev, allowed, disabled)
    trials = []
    best = disabled
    target = (baseline["edits"], -baseline["exact"], 0)
    for ceiling in (.45, .7, .9):
        for minimum in (.55, .7, .85):
            for gain in (.02, .1, .2):
                policy = ceiling, minimum, gain
                m = metrics(dev, allowed, policy)
                trials.append(dict(ceiling=ceiling, minimum=minimum, gain=gain, **m))
                rank = m["edits"], -m["exact"], m["extra_calls"]
                if m["exact"] >= baseline["exact"] and rank < target:
                    target, best = rank, policy
    return best, trials


def assert_ids(found, expected, name):
    if set(found) != set(expected):
        raise ValueError(f"{name}: missing {len(set(expected)-set(found))}, extra {len(set(found)-set(expected))}")


def score(output, baseline):
    index = json.loads((OUT / "index.json").read_bytes())
    expected = {cid for info in index.values() for cid in info["candidates"].values()}
    generated = load(OUT / "candidates.jsonl", "test")
    assert_ids(generated, expected, "candidate manifest")
    alternative = load(output)
    assert_ids(alternative, expected, "candidate outputs")
    original = load(baseline) if baseline else {}
    truths = {}
    for dataset, size in SIZES.items():
        base = DATA / dataset
        truth = load(base / "lines.jsonl", "test")
        if len(truth) != size:
            raise ValueError(f"Unexpected source count for {dataset}")
        if not baseline:
            rows = load(base / "runs/crop-maomi-0/rows.jsonl")
            assert_ids(rows, truth, "original outputs")
            original.update(rows)
        for uid, item in truth.items():
            info = index[uid]
            if (info["dataset"] != dataset or info["part"] != partition(dataset, item["page"])
                    or info["sha256"] != item["sha256"]):
                raise ValueError(f"Source mismatch: {uid}")
            truths[uid] = item["text"]
    assert_ids(original, index, "all original outputs")
    assert_ids(truths, index, "all originals")

    def evaluation_set(part):
        # Edit counts are never passed into choose(). Collect costs once per split.
        records = []
        for uid, info in index.items():
            if info["part"] != part:
                continue
            a = decode(original[uid])
            b = {op: decode(alternative[cid]) for op, cid in info["candidates"].items()}
            label = truths[uid]
            costs = {key: (len(label), edits(label, value)[0], label == value, not value)
                     for key, (value, _) in dict(original=a, **b).items()}
            records.append((uid, a, b, costs))
        return records

    dev = evaluation_set("dev")
    tuned = {}
    tuning = []
    for mode, allowed in GROUPS.items():
        policy, trials = tune(dev, allowed)
        tuned[mode] = policy
        tuning.extend(dict(mode=mode, **r) for r in trials)
    policies = {"original": (0., 1., 1.), **tuned}
    frozen = {name: dict(ceiling=p[0], minimum=p[1], gain=p[2]) for name, p in policies.items()}
    (OUT / "policy.json").write_bytes(json.dumps(frozen, indent=2).encode())
    write_csv("development.csv", tuning)
    held = evaluation_set("holdout")
    results = []
    ids = []
    for part, records in (("dev", dev), ("holdout", held), ("combined", dev + held)):
        for dataset in (*SIZES, "both"):
            group = [x for x in records if dataset == "both" or index[x[0]]["dataset"] == dataset]
            for name, policy in policies.items():
                values = metrics(group, GROUPS.get(name, set()), policy)
                row = dict(part=part, dataset=dataset, mode=name, **values)
                results.append(row)
                if part == "holdout" and (name in ("all", "original") or dataset == "both"):
                    print(dataset, name, values)
    for uid, a, b, _ in dev + held:
        op, calls = choose(a, b, GROUPS["all"], policies["all"])
        ids.append(dict(id=uid, dataset=index[uid]["dataset"], part=index[uid]["part"],
                        chosen=op, extra_calls=calls))
    write_csv("quality.csv", results)
    write_csv("decisions.csv", ids)
    print("Development-selected thresholds:", frozen)


def main():
    global DATA, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "score"])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--results", type=Path, help="Candidate Runner rows.jsonl")
    parser.add_argument("--baseline", type=Path, help="Combined baseline rows.jsonl in place of sixth-round baseline")
    args = parser.parse_args()
    DATA, OUT = args.data, args.out
    if args.mode == "prepare":
        prepare()
    else:
        score(args.results or OUT / "crop/rows.jsonl", args.baseline)


if __name__ == "__main__":
    main()
