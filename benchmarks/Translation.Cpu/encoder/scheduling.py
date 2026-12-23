"""Compare a single parallel session and two single-threaded sessions with a shared two-core limit."""
import argparse
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "reference/data"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(DATA.parent))
from corpus import SEED
from report import summarize
from run import LAB, WEIGHTS
from score import compare, index_report

CONFIGS = [(1, 1), (8, 1), (8, 2)]
RUNNER = LAB / "encoder/scheduling/bin/Runner/release/Runner.dll"


def select_inputs():
    records = {}
    used = {json.loads(line)["line"] for line in (DATA / "warmup.en-zh.jsonl").read_bytes().splitlines()}
    for direction, quota in [("en-zh", 2), ("zh-en", 1), ("fr-en", 1)]:
        rows = list(map(json.loads, (DATA / f"tune.{direction}.jsonl").read_bytes().splitlines()))
        for group in range(1, 6):
            items = [row for row in rows if row["group"] == f"q{group}" and row["line"] not in used]
            for item in items[:quota]:
                records[item["id"]] = item
                used.add(item["line"])
    if len(records) != 20 or len({item["text"] for item in records.values()}) != 20:
        raise ValueError("Expected 20 disjoint inputs")
    return records


def execute(path, model, clients, workers, manifest, cycle):
    order = list(manifest.values())
    random.Random(SEED + cycle).shuffle(order)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        inputs = Path(folder) / "tune-mixed.jsonl"
        inputs.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in order), encoding="utf8")
        output = Path(folder) / path.name
        command = ["dotnet", RUNNER, model, WEIGHTS[model], inputs, DATA / "warmup.en-zh.jsonl",
                   output, clients, workers, 1280, 1, 2]
        subprocess.run(list(map(str, command)), check=True, stdout=subprocess.DEVNULL,
                       env=dict(os.environ, DOTNET_TieredCompilation="0"))
        output.replace(path)


def run(generate):
    folder = HERE / "scheduling"
    folder.mkdir(exist_ok=True)
    manifest = select_inputs()
    measured = {}
    for model in ("small100", "m2m100"):
        canonical = None
        for cycle in range(3):
            for clients, workers in CONFIGS[cycle:] + CONFIGS[:cycle]:
                group = f"{model}.c{clients}.w{workers}"
                path = folder / f"{group}.r{cycle}.json"
                if generate and not path.exists():
                    execute(path, model, clients, workers, manifest, cycle)
                rows = index_report(path, manifest, cycle)
                summary = json.loads(path.read_bytes())["summary"]
                if (summary["clients"], summary["workers"], summary["cores"], summary["affinity"],
                    summary["remainingBudget"]) != (clients, workers, 2, 1280, 0):
                    raise ValueError("Unexpected scheduling or budget in " + path.name)
                if canonical is None:
                    canonical = rows
                changes = compare(canonical, rows, manifest)
                if changes["mismatches"]:
                    raise ValueError(f"Generation changed in {path.name}: {changes['mismatches'][0]}")
                metrics = summarize(path)
                metrics["matchingRows"] = changes["matchingRows"]
                measured.setdefault(group, []).append(metrics)
                print(path.name, metrics["success"], round(metrics["rate"], 3), round(metrics["p95"]), flush=True)
    report = {}
    for name, rounds in measured.items():
        fields = ["rate", "p50", "p95", "serviceP95", "queueP95", "cpuMsPerSuccess", "cores", "controlled",
                  "peak", "rss", "loadMs", "firstMs", "allocated", "charsPerSecond", "tokensPerSecond"]
        medians = {key: median(r[key] for r in rounds) for key in fields}
        report[name] = dict(rounds=rounds, median=medians)
    (folder / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    run(parser.parse_args().run)
