"""Validate paired Web records and report the queue share of the P95 request."""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

from community_report import check_plan
from concurrency import MODELS
from round4_report import inspect
from round5 import CPUS


def collect(plan_path, results, pairs):
    raw = plan_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    plan = json.loads(raw)
    check_plan(plan)
    cases = [plan["cases"][k] for k in plan["orders"][0]]
    references = {}
    for pair in range(1, pairs + 1):
        levels = (1, 8, 32) if pair == 1 else (8, 32)
        for level in levels:
            paths = [
                results / f"{tag}{pair}-mixed-{level}.json"
                for tag in ("base", "candidate")
            ]
            for path in paths:
                data = json.loads(path.read_bytes())
                records = data["records"]
                n = len(records)
                if n != (100 if pair == 1 else 60):
                    raise ValueError(f"Wrong request count in {path}")
                values = inspect(
                    path,
                    digest,
                    cases[:n],
                    MODELS[:3],
                    level,
                    "int8",
                    references,
                    cpus=CPUS,
                )
                selected = sorted(records, key=lambda row: row["ms"])[
                    math.ceil(0.95 * n) - 1
                ]
                yield dict(
                    build=path.stem.split("-")[0],
                    clients=level,
                    requests=n,
                    **values,
                    p95RequestModel=selected["model"],
                    p95RequestQueueMs=selected["queueMs"],
                    p95RequestQueueFraction=selected["queueMs"] / selected["ms"],
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--pairs", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    rows = list(collect(args.plan, args.results, args.pairs))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
