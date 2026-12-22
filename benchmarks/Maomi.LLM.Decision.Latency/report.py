"""Validate matched requests before reporting single-request latency."""

import argparse
import json
import math
import statistics
from pathlib import Path

from community_report import require_same_gguf

parser = argparse.ArgumentParser()
parser.add_argument("results", type=Path)
parser.add_argument("--baseline", type=Path)
parser.add_argument("--baseline-repeat", type=Path, nargs="+", default=[])
parser.add_argument("--repeat", type=Path, nargs="+", default=[])
parser.add_argument("--references", type=Path, nargs="+")
parser.add_argument(
    "--questions", type=Path, default=Path(__file__).with_name("questions.json")
)
args = parser.parse_args()
if args.baseline_repeat and not args.baseline:
    parser.error("--baseline-repeat requires --baseline")
plan = json.loads(args.questions.read_text("utf8"))
truth = {row["id"]: row["truth"] for row in plan["cases"]}
keys = [
    (plan["cases"][i]["id"], r) for r, order in enumerate(plan["orders"]) for i in order
]


def read(folder, engine, model, threads):
    mode = "pinned" if threads else "default"
    file = folder / f"{engine}-{model}-{threads}-{mode}.json"
    data = json.loads(file.read_text("utf8"))
    if data["name"] != model or data["threads"] != threads:
        raise ValueError(f"Wrong model or thread count in {file}")
    rows = data["records"]
    if [(x["id"], x["round"]) for x in rows] != keys:
        raise ValueError(f"Wrong sample or order in {file}")
    if any(not 0 <= x["prob"] <= 1 or not 0 < x["ms"] < math.inf for x in rows):
        raise ValueError(f"Invalid measurement in {file}")
    if engine == "llama" and any(x["cache"] != 0 for x in rows):
        raise ValueError(f"Cached requests in {file}")
    return data


def compare(result, other):
    if result["name"] in ("v4", "v5", "q4", "q4-int8"):
        require_same_gguf(result, other)
    elif result.get("file") and other.get("file") and result["file"] != other["file"]:
        raise ValueError("Model file mismatch")
    if result.get("meta") and other.get("meta") and result["meta"] != other["meta"]:
        raise ValueError("Prompt or token mismatch")
    delta = 0
    for left, right in zip(result["records"], other["records"], strict=True):
        if left["count"] is not None and left["count"] != right["count"]:
            raise ValueError(f"Token count mismatch on {left['id']}")
        if (left["prob"] >= 0.5) != (right["prob"] >= 0.5):
            raise ValueError(f"Classification mismatch on {left['id']}")
        delta = max(delta, abs(left["prob"] - right["prob"]))
    return delta


def latency(runs):
    times = [sorted(x["ms"] for x in run["records"]) for run in runs]
    medians = [statistics.median(values) for values in times]
    p95s = [values[math.ceil(0.95 * len(values)) - 1] for values in times]
    return statistics.median(medians), statistics.median(p95s), medians


def maomi_runs(folder, repeats, model, threads):
    runs = [read(folder, "maomi", model, threads)]
    mode = "pinned" if threads else "default"
    for repeat in repeats:
        # Earlier experiments repeated only the four-core setting.
        if threads == 4 or (repeat / f"maomi-{model}-{threads}-{mode}.json").exists():
            runs.append(read(repeat, "maomi", model, threads))
    return runs


def reference_runs(engine, model, threads, result):
    runs = []
    for folder in args.references or [args.results]:
        if (folder / f"{engine}-{model}-{threads}-pinned.json").exists():
            runs.append(read(folder, engine, model, threads))
    if not runs:
        raise ValueError(f"Missing reference for {model} / {threads}")
    return latency(runs), max(compare(result, run) for run in runs)


for model in ("v4", "v5", "q4", "verdict", "watt"):
    single = read(args.results, "maomi", model, 1)
    for threads in (1, 4, 0):
        runs = maomi_runs(args.results, args.repeat, model, threads)
        result = runs[0]
        if any(compare(run, single) != 0 for run in runs):
            raise ValueError(f"Probability drift across processes for {model}")
        rows = result["records"]
        p50, p95, medians = latency(runs)
        summary = dict(
            model=model,
            threads=threads,
            p50=p50,
            runs=medians,
            p95=p95,
            cpu_ms=result["cpuMs"] / len(rows),
            allocated=result["allocatedBytes"] / len(rows),
            peak_mib=result["peakBytes"] / 2**20,
            correct=sum(
                (x["prob"] >= 0.5) == truth[x["id"]] for x in rows if x["round"] == 0
            ),
        )
        if args.baseline:
            old_runs = maomi_runs(args.baseline, args.baseline_repeat, model, threads)
            old = old_runs[0]
            before_delta = max(compare(result, run) for run in old_runs)
            if before_delta != 0:
                raise ValueError(
                    f"Baseline probability drift for {model}: {before_delta}"
                )
            before, before95, before_runs = latency(old_runs)
            summary.update(
                before=before,
                before95=before95,
                before_runs=before_runs,
                before_delta=before_delta,
                before_allocated=old["allocatedBytes"] / len(rows),
                before_peak_mib=old["peakBytes"] / 2**20,
            )
        if threads:
            engine = "torch" if model in ("watt", "verdict") else "llama"
            (ref50, ref95, ref_runs), ref_delta = reference_runs(
                engine, model, threads, result
            )
            summary.update(
                ref50=ref50,
                ref95=ref95,
                ref_runs=ref_runs,
                gain_pct=100 * (1 - p50 / ref50),
                ref_delta=ref_delta,
            )
            if model == "verdict":
                (batch50, _, batch_runs), batch_delta = reference_runs(
                    "torch", "verdict-batch", threads, result
                )
                summary.update(
                    batch50=batch50,
                    batch_runs=batch_runs,
                    batch_delta=batch_delta,
                    batch_gain_pct=100 * (1 - p50 / batch50),
                )
        print(json.dumps(summary))
