"""Run a serial, order-balanced CPU comparison in a fresh process per cell."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("base")
parser.add_argument("current")
parser.add_argument("out", type=Path)
parser.add_argument("--count", type=int, default=100)
parser.add_argument("--cpu", default="0,2,4,6")
parser.add_argument("--workers", default="1")
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--variants", default="base,managed,ort")
parser.add_argument("--threads", type=int, help="Cap intra-op threads without changing process affinity")
parser.add_argument("--offset", type=int, default=0)
parser.add_argument("--dataset", default="artifacts/coco")
parser.add_argument("--list", choices=["test", "all"], default="test")
parser.add_argument("--model", default="artifacts/yolov8n")
parser.add_argument("--confidence", default="0.25")
parser.add_argument("--iou", default="0.45")
parser.add_argument("--decoder", choices=["skia", "turbo", "scaled", "reuse"], default="skia")
parser.add_argument("--fixed-order", action="store_true")
args = parser.parse_args()
cpus = [int(c) for c in args.cpu.split(",")]
if sys.platform == "win32":
    import psutil
    psutil.Process().cpu_affinity(cpus)
else:
    os.sched_setaffinity(0, cpus)
env = dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT=str(len(cpus)))
for turn in range(args.offset, args.offset + args.rounds):
    for workers in map(int, args.workers.split(",")):
        variants = args.variants.split(",")
        rotation = turn % len(variants)
        for variant in variants[rotation:] + variants[:rotation]:
            exe = args.base if variant == "base" else args.current
            engine = "ort" if variant == "ort" else "managed"
            threads = max(1, len(cpus) // workers) if engine == "ort" else len(cpus)
            if args.threads is not None:
                if args.threads < 1:
                    raise ValueError("threads must be positive")
                threads = min(threads, args.threads)
            folder = args.out / f"{variant}-c{len(cpus)}-w{workers}-r{turn}"
            if (folder / "summary.json").exists():
                raise FileExistsError(folder)
            index = 0 if args.fixed_order else turn % 3
            command = [exe, args.model, args.dataset, f"{args.list}{index}.txt", str(folder), engine,
                       str(threads), str(workers), str(args.count), args.confidence, args.iou, variant if variant in ("reuse", "adapter") else args.decoder]
            if exe.endswith(".dll"):
                command.insert(0, "dotnet")
            subprocess.run(command, check=True, env=env)
