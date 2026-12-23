"""Run one persistent process for each model and CPU configuration."""

import argparse
import json
import os
import statistics
import subprocess
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
MODELS = ["v4", "v5", "q4", "verdict", "watt"]


def measure(args, name, threads):
    mode = "pinned" if threads else "default"
    env = os.environ.copy()
    if threads:
        env["DOTNET_TieredCompilation"] = "0"
    else:
        env.pop("DOTNET_TieredCompilation", None)
    process = psutil.Process()
    original = process.cpu_affinity()
    try:
        if threads:
            process.cpu_affinity(args.cpus[:threads])
        result = subprocess.check_output(
            ["dotnet", args.dll, name, str(threads), args.questions, args.weights],
            env=env,
            encoding="utf8",
        )
    finally:
        process.cpu_affinity(original)
    data = json.loads(result)
    times = [row["ms"] for row in data["records"]]
    print(name, mode, threads, round(statistics.median(times), 2), flush=True)
    (args.output / f"maomi-{name}-{threads}-{mode}.json").write_text(result, "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dll", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--questions", type=Path, default=HERE / "questions.json")
    parser.add_argument("--models", nargs="+", choices=MODELS + ["q4-int8", "v4-int8", "v5-int8", "v4-packed", "v5-packed"], default=MODELS)
    parser.add_argument(
        "--threads", nargs="+", type=int, choices=[0, 1, 4], default=[1, 4, 0]
    )
    parser.add_argument("--cpus", nargs=4, type=int, default=[2, 4, 6, 8])
    args = parser.parse_args()
    plan = json.loads(args.questions.read_text("utf8"))
    cases = plan["cases"]
    if not cases or not plan["orders"]:
        raise ValueError("Empty benchmark plan.")
    for key in ("id", "question", "evidence"):
        values = [row[key].strip() for row in cases + plan["warmup"]]
        if not all(values) or len(set(values)) != len(values):
            raise ValueError(f"Expected distinct non-empty values for {key}.")
    if any(sorted(order) != list(range(len(cases))) for order in plan["orders"]):
        raise ValueError("Each round must visit each case exactly once.")
    args.output.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        for thread_count in args.threads:
            measure(args, model, thread_count)
