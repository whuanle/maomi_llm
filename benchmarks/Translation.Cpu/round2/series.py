"""Round two. Use the same isolated builds and manifests as the first series."""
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
from run import WEIGHTS, LAB, exclusive

MODELS = ("small100", "m2m100")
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


def qingyi(split, versions, rounds):
    with tempfile.TemporaryDirectory(dir=LAB) as folder:
        manifest = Path(folder) / "batch.jsonl"
        for cycle in range(rounds):
            for pair in ("en-zh", "zh-en"):
                lines = (DATA / f"{split}.{pair}.jsonl").read_bytes().splitlines()
                random.Random(20261223 + cycle).shuffle(lines)
                manifest.write_bytes(b"\n".join(lines) + b"\n")
                for clients, size in ((1, 1), (8, 2)):
                    baseline = None
                    offset = cycle % len(versions)
                    for version in versions[offset:] + versions[:offset]:
                        name = f"qingyi.{pair}.{split}.c{clients}.s{size}.r{cycle}.{version}.json"
                        output = ROOT / "qingyi" / name
                        with exclusive():
                            result = execute(output, ["dotnet", LAB / version / "bin/Batch/release/Batch.dll",
                                                     WEIGHTS["qingyi"], manifest, DATA / f"warmup.{pair}.jsonl",
                                                     output, 85, clients, size])
                        if baseline is None:
                            baseline = result
                        if result != baseline:
                            raise ValueError(name)


def reference():
    for cycle in range(3):
        for model in MODELS:
            subprocess.run([sys.executable, "-B", BENCH / "reference/converted_batch.py", "--model", model,
                            "--split", "dev", "--cycle", str(cycle), "--config", "8", "1", "4",
                            "--out", ROOT / "ct2", "--lock", LAB / "formal.lock"], check=True)


def quality(model, mask):
    # Quality only. These replays can share the host, so omit them from speed tables.
    if mask.bit_count() < 4:
        raise ValueError("Need four logical CPUs for the quality replay")
    for pair in ("en-zh", "zh-en"):
        corpus = DATA / f"devtest.{pair}.jsonl"
        lines = corpus.read_bytes().splitlines()
        random.Random(20261223).shuffle(lines)
        with tempfile.TemporaryDirectory(dir=LAB) as folder:
            manifest = Path(folder) / corpus.name
            manifest.write_bytes(b"\n".join(lines) + b"\n")
            path = ROOT / "quality" / f"{model}.{pair}.devtest.r2final.json"
            outputs = execute(path, ["dotnet", LAB / "r2final/bin/Runner/release/Runner.dll",
                                     model, WEIGHTS[model], manifest, DATA / f"warmup.{pair}.jsonl",
                                     path, 8, 8, mask, 1, 4])
            before = ROOT.parent / "encoder/quality" / f"{model}.{pair}.devtest.check.json"
            original = json.loads(before.read_bytes())["results"]
            expected = [(row["id"], row["status"], row["output"]) for row in original]
            if len(outputs) != 1012 or outputs != expected:
                raise ValueError(f"Check individual results for {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["qingyi", "ct2", *MODELS])
    parser.add_argument("--mask", type=int, default=85)
    parser.add_argument("--versions", nargs="+", default=["r2base", "r2vnni", "r2search"])
    parser.add_argument("--split", choices=("dev", "tune"), default="tune")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.mode == "qingyi":
        qingyi(args.split, args.versions, args.rounds)
    elif args.mode == "ct2":
        reference()
    else:
        quality(args.mode, args.mask)


if __name__ == "__main__":
    main()
