"""Verify the complete mirrored experiment and emit per-run and pooled statistics."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

from run import HERE, N, ORDER, SEEDS, select
from audit import GOLD, WEIGHT_SHA, digest, require, summarize

sys.path.insert(0, str(HERE.parent / "round8"))
from replay import replay


def verify_report(report, cases, gold, policy):
    require(report["pool"] is (policy in ("pool", "compact")), "pool flag")
    require(report["exact"] is (policy in ("exact", "compact")), "reservation flag")
    for key in ("cpuMs", "seconds", "allocated", "peak"):
        require(math.isfinite(report[key]) and report[key] > 0, key)
    summarize(report, cases, gold, policy, 8)
    rows = report["results"]
    require(len(rows) == N, "length")
    lengths = [(r["prompt"], len(r["ids"]) - r["prompt"]) for r in rows]
    events, windows = replay(lengths, exact=report["exact"])
    first = rows[0]["window"]
    require(
        events == [(r["window"] - first, r["neighbours"]) for r in rows],
        "admission trace",
    )
    require(all(a["admitted"] < b["admitted"] for a, b in zip(rows, rows[1:])), "FIFO")
    require(report["steps"] == sum(w["steps"] for w in windows), "decode trace")
    require(report["windows"] == len(windows), "window trace")
    require(
        replay(lengths, exact=False)[0] != replay(lengths, exact=True)[0],
        "KV not exercised",
    )
    return windows


def summary(seed, policy, group):
    rows = [row for report, _ in group for row in report["results"]]
    n = len(rows)
    seconds = sum(report["seconds"] for report, _ in group)
    cpu_ms = sum(report["cpuMs"] for report, _ in group)

    def percentile(key, q):
        return sorted(r[key] - r["sent"] for r in rows)[math.ceil(n * q) - 1] / 1000

    return dict(
        seed=seed,
        policy=policy,
        count=n,
        seconds=seconds,
        rps=n / seconds,
        cpuMs=cpu_ms / n,
        cores=cpu_ms / 1000 / seconds,
        allocMiB=sum(r["allocated"] for r, _ in group) / n / 2**20,
        peakMiB=max(r["peak"] for r, _ in group) / 2**20,
        queueP50s=percentile("admitted", 0.5),
        queueP95s=percentile("admitted", 0.95),
        p50s=percentile("received", 0.5),
        p95s=percentile("received", 0.95),
        steps=sum(r["steps"] for r, _ in group),
        **{
            k: sum(w[k] for _, windows in group for w in windows)
            for k in ("width1", "width2", "width3", "cache")
        },
    )


def validate(folder):
    config = json.loads((folder / "config.json").read_bytes())
    require(
        config["weight"] == WEIGHT_SHA
        and config["reference"] == digest(GOLD.read_bytes()),
        "model or reference hash",
    )
    require(config["cpus"] == [12, 13, 14, 15], "affinity")
    gold = {
        r["id"]: r["output"]
        for r in json.loads(GOLD.read_bytes())["results"]
        if r["status"] == "ok"
    }
    require(len(gold) == 100, "reference")
    require(len(config["runs"]) == len(ORDER) * len(SEEDS), "run count")
    rows = []
    groups = {p: [] for p in ORDER}
    for i, seed in enumerate(SEEDS):
        data, warm = select(seed)
        require(
            (folder / f"{seed}.dev.jsonl").read_bytes() == data
            and (folder / f"{seed}.warmup.jsonl").read_bytes() == warm,
            "inputs",
        )
        cases = [json.loads(line) for line in data.splitlines()]
        for policy in ORDER if i == 0 else ORDER[::-1]:
            entry = config["runs"][len(rows)]
            name = f"{seed}.{policy}.json"
            raw = (folder / name).read_bytes()
            require(
                entry
                == dict(
                    file=name,
                    manifest=digest(data),
                    warmup=digest(warm),
                    sha256=digest(raw),
                ),
                "run order or hash",
            )
            report = json.loads(raw)
            windows = verify_report(report, cases, gold, policy)
            groups[policy].append((report, windows))
            rows.append(summary(seed, policy, [(report, windows)]))
    rows.extend(summary("all", p, groups[p]) for p in ORDER)
    return rows


def effects(rows):
    """Hold the other factor fixed except for the final combined contrast."""
    pairs = [
        ("rolling", "pool"),
        ("exact", "compact"),
        ("rolling", "exact"),
        ("pool", "compact"),
        ("rolling", "compact"),
    ]
    metrics = ("rps", "cpuMs", "allocMiB", "queueP95s", "p95s", "steps")
    for seed in (*SEEDS, "all"):
        data = {r["policy"]: r for r in rows if r["seed"] == seed}
        for base, test in pairs:
            changes = {
                k + "Pct": 100 * (data[test][k] / data[base][k] - 1) for k in metrics
            }
            yield dict(seed=seed, base=base, test=test, **changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, default=HERE / "results", nargs="?")
    parser.add_argument("--effects", action="store_true")
    args = parser.parse_args()
    rows = validate(args.folder)
    if args.effects:
        rows = list(effects(rows))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
