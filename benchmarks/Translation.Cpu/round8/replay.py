"""Reconstruct three-row admission and KV usage from audited token lengths."""

import argparse
import csv
import json
from pathlib import Path
import random
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round7"))
from audit import GOLD, require, validate  # noqa: E402


def replay(lengths, *, exact=False, limit=160):
    """Saturated FIFO. Each pair gives prompt size and generated size including EOS."""
    capacity = 3 * (512 + limit - 1)
    events, windows = [], []
    cursor = 0
    while cursor < len(lengths):
        start = cursor
        occupied = steps = 0
        active = []
        widths = [0, 0, 0]
        while True:
            reserved = sum(remaining for _, remaining in active)
            require(occupied + reserved <= capacity, "future KV overflow")
            if cursor < len(lengths) and len(active) < 3:
                prompt, generated = lengths[cursor]
                require(1 <= prompt <= 512 and 1 <= generated <= limit, "lengths")
                new = (prompt if exact else 512) + limit - 1
                if occupied + reserved + new <= capacity:
                    events.append((len(windows), len(active)))
                    occupied += prompt
                    if generated > 1:
                        active.append((generated - 1, limit - 1))
                    cursor += 1
                    continue
            if not active:
                break
            widths[len(active) - 1] += 1
            steps += 1
            occupied += len(active)
            active = [(d - 1, r - 1) for d, r in active if d > 1]
        windows.append(
            dict(
                first=start + 1,
                last=cursor,
                cache=occupied,
                free=capacity - occupied,
                steps=steps,
                width1=widths[0],
                width2=widths[1],
                width3=widths[2],
            )
        )
    return events, windows


def verify_trace(report):
    rows = report["results"]
    lengths = [(r["prompt"], len(r["ids"]) - r["prompt"]) for r in rows]
    events, windows = replay(lengths, exact=report["policy"] == "compact")
    first = rows[0]["window"]
    require(
        events == [(r["window"] - first, r["neighbours"]) for r in rows],
        "admission trace",
    )
    require(
        all(a["admitted"] < b["admitted"] for a, b in zip(rows, rows[1:])), "FIFO order"
    )
    require(sum(w["steps"] for w in windows) == report["steps"], "decode trace")
    require(len(windows) == report["windows"] > 1, "missing drain/reset")
    for window in windows[:-1]:
        next_prompt = lengths[window["last"]][0]
        needed = next_prompt + 159 if report["policy"] == "compact" else 671
        require(window["free"] < needed, "premature reset")
    return windows


def experiment():
    data = json.loads(GOLD.read_bytes())["results"]
    lengths = [(r["output"]["inputTokens"], len(r["output"]["ids"])) for r in data]
    require(len(lengths) == 100, "reference")
    totals = []
    for seed in range(20261227, 20262227):
        ordered = random.Random(seed).sample(lengths, len(lengths))
        row = []
        for exact in (False, True):
            _, windows = replay(ordered, exact=exact)
            row.extend([len(windows), sum(w["steps"] for w in windows)])
        totals.append(row)
    medians = [statistics.median(column) for column in zip(*totals)]
    print("median windows/steps, fixed then exact", medians)
    print(
        "steps lower/equal/higher",
        *(
            sum((a > b) - (a < b) == sign for _, a, _, b in totals)
            for sign in (1, 0, -1)
        ),
    )


def audit(folder):
    stats = validate(folder)
    config = json.loads((folder / "config.json").read_bytes())
    require(
        config["cpus"] == [16, 17, 18, 19]
        and config["clients"] == 8
        and config["perBand"] >= 7
        and config["rounds"] >= 2,
        "long run settings",
    )
    traces = []
    for row in stats:
        if row["policy"] == "rolling":
            report = json.loads((folder / f'{row["seed"]}.rolling.json').read_bytes())
            traces.extend(
                dict(seed=row["seed"], policy="rolling", window=i, **w)
                for i, w in enumerate(verify_trace(report), 1)
            )
    return traces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    folder = parser.parse_args().folder
    if folder:
        traces = audit(folder)
        writer = csv.DictWriter(sys.stdout, fieldnames=traces[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(traces)
    else:
        experiment()
