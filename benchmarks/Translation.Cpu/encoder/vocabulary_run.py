"""Alternate unmodified, ungrouped and jointly projected Marian requests on the same two cores."""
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
sys.path[:0] = [str(HERE.parent), str(DATA.parent)]
from corpus import SEED
from report import summarize
from run import LAB, WEIGHTS
from score import compare, index_report


def run_one(args, cycle, layout, manifest, target):
    rows = list(manifest.values())
    random.Random(SEED + cycle).shuffle(rows)
    runner = LAB / "base" if layout == "original" else args.build
    grouped = layout.startswith("group")
    workers = 2 if layout in ("original", "two") else 8
    with tempfile.TemporaryDirectory(dir=args.build) as scratch:
        inputs = Path(scratch) / "sentences.jsonl"
        inputs.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf8")
        output = Path(scratch) / target.name
        command = ["dotnet", runner / "bin/Runner/release/Runner.dll", "marian", WEIGHTS["marian-f32"],
                   inputs, DATA / "warmup.en-zh.jsonl", output, 8, workers, 1280, 1, 2]
        subprocess.run(list(map(str, command)), check=True, timeout=130, stdout=subprocess.DEVNULL,
                       env=dict(os.environ, DOTNET_TieredCompilation="0", MARIAN_GROUP=str(int(grouped)),
                                MARIAN_COOPERATE=str(int(layout == "group-coop"))))
        output.replace(target)


def experiment(args):
    folder = HERE / "vocabulary" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {row["id"]: row for row in map(json.loads, (DATA / f"{args.split}.en-zh.jsonl").read_bytes().splitlines())}
    groups = {name: [] for name in args.layouts}
    truth = None
    if args.split == "dev":
        original = HERE.parent / "light-final/marian-f32.en-zh.dev100.b2.c8.w4.r0.base.json"
        truth = index_report(original, manifest, 0)
    for cycle in range(args.rounds):
        offset = cycle % len(groups)
        for name in args.layouts[offset:] + args.layouts[:offset]:
            path = folder / f"{args.split}.{name}.r{cycle}.json"
            if args.run and not path.exists():
                run_one(args, cycle, name, manifest, path)
            rows = index_report(path, manifest, cycle)
            meta = json.loads(path.read_bytes())["summary"]
            if (meta["clients"], meta["cores"], meta["affinity"], meta["success"]) != (8, 2, 1280, len(rows)):
                raise ValueError("Unexpected resources or unsuccessful translations in " + path.name)
            if meta.get("remainingBudget", 0) != 0 or max(meta.get("permitPeaks", [2])) > 2:
                raise ValueError("Unexpected resource use in " + path.name)
            if truth is None:
                truth = rows
            diff = compare(truth, rows, manifest)
            if diff["mismatches"]:
                raise ValueError(f"Generation changed in {path.name}: {diff['mismatches'][0]}")
            stats = summarize(path)
            stats["matchingRows"] = diff["matchingRows"]
            if name.startswith("group"):
                info = meta["vocabulary"]
                calls = sum(info["batches"])
                projected = sum(i * n for i, n in enumerate(info["batches"]))
                assert projected == sum(row["output"]["generated"] for row in rows.values())
                stats.update(averageBatch=projected / calls, retries=info["retries"],
                             waitMsPerToken=info["waitMs"] / projected, maxWait=info["maxWaitMs"],
                             headMsPerToken=info["computeMs"] / projected)
            groups[name].append(stats)
            print(path.name, round(stats["rate"], 3), round(stats["p95"]), round(stats["cpuMsPerSuccess"]),
                  "rows/call", round(stats.get("averageBatch", 1), 2), "retries", stats.get("retries", 0), flush=True)
    report = {}
    for name, rounds in groups.items():
        metrics = {key: median(row[key] for row in rounds)
                   for key, value in rounds[0].items() if isinstance(value, (int, float))}
        report[name] = dict(median=metrics, rounds=rounds)
    (folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--split", choices=["tune", "dev"], default="tune")
    parser.add_argument("--build", type=Path, default=LAB / "encoder/vocab")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--layouts", nargs="+", choices=["original", "two", "eight", "group", "group-coop"],
                        default=["original", "two", "eight", "group"])
    experiment(parser.parse_args())
