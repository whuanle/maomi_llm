"""Check C# rotation against the independent Python policy and baseline CTC outputs."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from probe import DATA, OUT, GROUPS, SIZES, assert_ids, choose, decode, edits, load


def check(args):
    root = args.root
    policy = json.loads((root / "policy.json").read_bytes())["rotate"]
    thresholds = tuple(policy[k] for k in ("ceiling", "minimum", "gain"))
    if thresholds != (.7, .55, .02):
        raise ValueError("Orientation thresholds differ from the tested v4 policy")
    index = json.loads((root / "index.json").read_bytes())
    alternative = load(args.candidates or root / "crop" / "rows.jsonl")
    expected = {cid for info in index.values() for cid in info["candidates"].values()}
    assert_ids(alternative, expected, "candidate outputs")
    exact = []
    perf = []
    for d, size in SIZES.items():
        truth = load(args.data / d / "lines.jsonl", "test")
        if len(truth) != size:
            raise ValueError(f"Unexpected input count: {d}")
        original = load(args.data / d / "runs/crop-maomi-0/rows.jsonl")
        assert_ids(original, truth, "original samples")
        predictions = {}
        for uid, item in truth.items():
            info = index[uid]
            if info["dataset"] != d or info["sha256"] != item["sha256"]:
                raise ValueError(f"Source mismatch: {uid}")
            source = decode(original[uid])
            choices = {k: decode(alternative[cid]) for k, cid in info["candidates"].items()}
            selected, retries = choose(source, choices, GROUPS["rotate"], thresholds)
            predictions[uid] = (source if selected == "original" else choices[selected], 1 + retries)
        first = {}
        for r in range(args.rounds):
            pair_ids = None
            for mode in ("normal", "rotate"):
                out = root / args.pattern.format(dataset=d, mode=mode, r=r)
                rows = load(out / "rows.jsonl")
                summary = json.loads((out / "summary.json").read_bytes())
                assert_ids(rows, truth, "native outputs")
                ordered = (list(rows), summary["manifestSha256"], summary["modelSha256"])
                if pair_ids is not None and ordered != pair_ids:
                    raise ValueError(f"Different order, images or model in {d} round {r}")
                pair_ids = ordered
                if summary["mode"] != mode or summary["success"] != size or summary["count"] != size:
                    raise ValueError(f"Run failed: {out}")
                delta = 0.
                for uid, row in rows.items():
                    (text, conf), calls = (decode(original[uid]), 1) if mode == "normal" else predictions[uid]
                    if text != row["text"] or row["calls"] != calls:
                        raise ValueError(f"Text or retries changed in {out} on {uid}")
                    delta = max(delta, abs(row["confidence"] - conf))
                if delta > 1e-5 or sum(x["calls"] for x in rows.values()) != summary["calls"]:
                    raise ValueError(f"Confidence or call count mismatch in {out}: {delta}")
                values = {k: summary[k] for k in ("calls", "rate", "p50", "p95", "p99", "peak", "allocated")}
                perf.append(dict(dataset=d, mode=mode, round=r, count=size, **values,
                                 cpu_ms=summary["cpuMs"]/size, max_confidence_delta=delta))
                first.setdefault(mode, rows)
        for split in ("dev", "holdout", "combined"):
            keys = [uid for uid in truth if split == "combined" or index[uid]["part"] == split]
            for mode, rows in first.items():
                chars = sum(len(truth[k]["text"]) for k in keys)
                errors = sum(edits(truth[k]["text"], rows[k]["text"])[0] for k in keys)
                correct = sum(rows[k]["text"] == truth[k]["text"] for k in keys)
                lost = sum(rows[k]["text"] != truth[k]["text"] == original[k]["text"] for k in keys)
                fixed = sum(rows[k]["text"] == truth[k]["text"] != original[k]["text"] for k in keys)
                exact.append(dict(dataset=d, part=split, mode=mode, count=len(keys), chars=chars, edits=errors,
                                  exact=correct, fixed=fixed, lost=lost, calls=sum(rows[k]["calls"] for k in keys),
                                  cer=100 * errors/chars, exact_pct=100 * correct/len(keys)))
                if split == "holdout":
                    print(exact[-1])
    for name, items in (("native-quality", exact), ("native-timing", perf)):
        with (root / f"{name}.csv").open("w", newline="", encoding="utf8") as file:
            writer = csv.DictWriter(file, fieldnames=list(items[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(items)
    for d in SIZES:
        for mode in ("normal", "rotate"):
            runs = [x for x in perf if x["dataset"] == d and x["mode"] == mode]
            print(d, mode, {k: round(median(x[k] for x in runs), 4) for k in ("rate", "p95", "cpu_ms")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--candidates", type=Path)
    p.add_argument("--pattern", default="{dataset}-{mode}-{r}")
    args = p.parse_args()
    if args.rounds < 1:
        p.error("rounds must be positive")
    check(args)
