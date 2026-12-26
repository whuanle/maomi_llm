"""Verify the 100-question HTTP matrix and emit one CSV row per measurement."""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

from community_report import check_plan
from concurrency import MODELS, payload, quantiles, summarize, validate

WORKLOADS = {"v4": MODELS[:1], "q4": MODELS[1:2], "v5": MODELS[2:3], "mixed": MODELS}
MATRIX = (
    ("base", "int8", WORKLOADS, (1, 8, 32)),
    ("candidate", "int8", WORKLOADS, (1, 8, 32)),
    ("ordinary", "default", WORKLOADS, (1, 8, 32)),
    ("candidate2", "int8", ("v4", "v5"), (8,)),
    ("base2", "int8", ("v4", "v5"), (8,)),
    ("base3", "int8", ("v4", "v5"), (8,)),
    ("candidate3", "int8", ("v4", "v5"), (8,)),
)


def inspect(path, digest, cases, models, level, mode, references, *, cpus=(0, 2, 4, 6)):
    report = json.loads(path.read_bytes())
    stats = report["capacity"]
    if (
        report["engine"] != path.stem.rsplit("-", 1)[0]
        or report["planSha256"] != digest
        or report["clients"] != level
        or report["mode"] != mode
        or report["cpus"] != list(cpus)
        or stats["cpuLimit"] != 4
        or stats["workers"] != 4
        or stats["queueLimit"] != 32
        or stats["queueTimeoutMs"] != 60000
        or not 1 <= stats["peakCompute"] <= 4
        or any(
            stats[k]
            for k in ("running", "queued", "rejected", "expired", "activeCompute")
        )
    ):
        raise ValueError(f"Wrong plan, settings or capacity in {path}")
    records = report["records"]
    correct = 0
    for i, (row, case) in enumerate(zip(records, cases, strict=True)):
        model = models[i % len(models)]
        if (
            (row["id"], row["model"], row["index"], row["round"], row["status"])
            != (case["id"], model, i, 0, 200)
            or not math.isfinite(row["ms"])
            or not 0 <= row["queueMs"] <= row["ms"]
        ):
            raise ValueError(f"Unexpected result at {path} row {i}")
        output = row["output"]
        validate(output, payload(model, case)[1])
        if "answer" in output:
            answer = output["answer"]
            if answer != (output["yesProbability"] >= 0.5):
                raise ValueError(f"Inconsistent decision at {path} row {i}")
        else:
            answer = output["label"] == case["question"] + " Yes"
        correct += answer == case["truth"]
        key = mode, model, case["id"]
        if references.setdefault(key, output) != output:
            raise ValueError(f"Output changed at {path} row {i} for {key}")

    summary = report["summary"]
    if (
        not math.isfinite(summary["seconds"])
        or summary["seconds"] <= 0
        or not 0 < summary["meanCpuCores"] < 4.1
        or summary["peakSampledRssBytes"] <= 0
    ):
        raise ValueError(f"Invalid process sample in {path}")
    measured = summarize(records, summary["seconds"])
    if any(summary[k] != v for k, v in measured.items()):
        raise ValueError(f"Inconsistent summary in {path}")
    latency = measured["latencyMs"]
    net = quantiles(r["ms"] - r["queueMs"] for r in records)
    return dict(
        rps=measured["successRps"],
        p50=latency["p50"],
        p95=latency["p95"],
        p99=latency["p99"],
        queueP95=measured["queueMs"]["p95"],
        minusQueueP95=net["p95"],
        cpuMs=summary["meanCpuCores"] * 1000 / measured["successRps"],
        cores=summary["meanCpuCores"],
        rssMiB=summary["peakSampledRssBytes"] / 2**20,
        controlledMiB=stats["controlledBytes"] / 2**20,
        correct=correct,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    raw = args.plan.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    plan = json.loads(raw)
    check_plan(plan)
    cases = [plan["cases"][k] for k in plan["orders"][0]]
    references = {}
    rows = []
    for tag, mode, workloads, levels in MATRIX:
        for name in workloads:
            for level in levels:
                models = WORKLOADS[name]
                path = args.results / f"{tag}-{name}-{level}.json"
                values = inspect(path, digest, cases, models, level, mode, references)
                rows.append(dict(build=tag, workload=name, clients=level, **values))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
