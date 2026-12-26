"""Run under the reference Python environment. Keep the timing runs exclusive."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
BENCH = ROOT.parent
sys.path.insert(0, str(BENCH))
from run import WEIGHTS, LAB

MODELS = ("marian-f32", "small100", "m2m100")
DATA = BENCH / "reference/data"


def execute(destination, args):
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".tmp")
        command = [temporary if value == destination else value for value in args]
        subprocess.run(list(map(str, command)), check=True, stdout=subprocess.DEVNULL,
                       env=dict(os.environ, DOTNET_TieredCompilation="0"))
        temporary.replace(destination)
    report = json.loads(destination.read_bytes())
    stats = report["summary"]
    print(destination.name, stats["success"], round(stats["rate"], 3), round(stats["p95"], 2), flush=True)
    return [(item["id"], item["status"], item["output"]) for item in report["results"]]


def measure():
    order = ["r3base", "r3final", "ct2"]
    for cycle in range(3):
        for model in MODELS[cycle:] + MODELS[:cycle]:
            for version in order[cycle:] + order[:cycle]:
                if version == "ct2":
                    command = [BENCH / "reference/converted_batch.py", "--model", model.split("-")[0],
                               "--split", "dev", "--cycle", cycle, "--config", 8, 1, 4,
                               "--out", ROOT / "ct2", "--lock", LAB / "formal.lock"]
                else:
                    command = [BENCH / "run.py", "--models", model, "--versions", version, "--beam", 1,
                               "--workers", 8, "--clients", 8, "--rounds", 1, "--start", cycle,
                               "--output", ROOT / "native"]
                print(cycle, model, version, flush=True)
                subprocess.run([sys.executable, "-X", "utf8", "-B", *map(str, command)],
                               stdout=subprocess.DEVNULL, check=True)


def baseline(model, pair):
    if model == "marian-f32":
        return BENCH / "encoder/quality/marian-f32.en-zh.devtest.batched.json"
    return BENCH / "round2/quality" / f"{model}.{pair}.devtest.r2final.json"


def scale():
    for workers, clients in [(4, [1, 8]), (8, [32])]:
        args = [BENCH / "run.py", "--versions", "r3base", "r3final", "--models", *MODELS,
                "--beam", 1, "--split", "tune", "--workers", workers, "--clients", *clients,
                "--rounds", 1, "--output", ROOT / "scale"]
        subprocess.run([sys.executable, "-B", *map(str, args)], check=True)


def quality(model, mask, direction):
    # Quality only. These replays can share the host, so omit them from speed tables.
    if mask.bit_count() < 4:
        raise ValueError("Need four logical CPUs for the quality replay")
    pairs = ["en-zh"] if model == "marian-f32" else ["en-zh", "zh-en"]
    if direction and direction not in pairs:
        raise ValueError("Unsupported direction")
    for pair in ([direction] if direction else pairs):
        corpus = DATA / f"devtest.{pair}.jsonl"
        lines = corpus.read_bytes().splitlines()
        random.Random(20261223).shuffle(lines)
        with tempfile.TemporaryDirectory(dir=LAB) as folder:
            manifest = Path(folder) / corpus.name
            manifest.write_bytes(b"\n".join(lines) + b"\n")
            path = ROOT / "quality" / f"{model}.{pair}.devtest.r3final.json"
            outputs = execute(path, ["dotnet", LAB / "r3final/bin/Runner/release/Runner.dll",
                                     model.split("-")[0], WEIGHTS[model], manifest, DATA / f"warmup.{pair}.jsonl",
                                     path, 8, 8, mask, 1, 4])
            before = baseline(model, pair)
            original = json.loads(before.read_bytes())["results"]
            expected = [(row["id"], row["status"], row["output"]) for row in original]
            if len(outputs) != 1012 or outputs != expected:
                raise ValueError(f"Check individual results for {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["measure", "scale", *MODELS])
    parser.add_argument("--mask", type=int, default=85)
    parser.add_argument("--direction", choices=["en-zh", "zh-en"])
    args = parser.parse_args()
    if args.mode == "measure":
        measure()
    elif args.mode == "scale":
        scale()
    else:
        quality(args.mode, args.mask, args.direction)
