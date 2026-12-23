"""Run FP32 batch-one raw inference from previously exported, byte-identical inputs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import psutil


parser = argparse.ArgumentParser()
parser.add_argument("runner", type=Path)
parser.add_argument("pt", type=Path)
parser.add_argument("export", type=Path)
parser.add_argument("--root", type=Path, default=Path("artifacts/reference"))
parser.add_argument("--cpu", default="0,2,4,6")
parser.add_argument("--count", type=int, default=100)
args = parser.parse_args()
scripts = Path(__file__).parent
cpus = list(map(int, args.cpu.split(",")))
psutil.Process().cpu_affinity(cpus)
threads = str(len(cpus))
env = dict(os.environ, DOTNET_PROCESSOR_COUNT=threads, DOTNET_TieredCompilation="0")
engines = ["accept", "ort-accept", "openvino", "ort", "pytorch", "ncnn", "opencv"]
for turn in range(3):
    order = engines[2 * turn:] + engines[:2 * turn]
    for engine in order:
        folder = args.root / f"{engine}-{turn}"
        if (folder / "summary.json").exists():
            raise FileExistsError(folder)
        if engine in ("accept", "ort-accept"):
            variant = "managed" if engine == "accept" else "ort"
            command = [str(args.runner), "artifacts/yolov8n", "artifacts/coco", f"test{turn}.txt",
                       str(folder), variant, threads, "1", str(args.count), ".25", ".45", "raw", "5"]
            if args.runner.suffix == ".dll":
                command.insert(0, "dotnet")
        else:
            command = [sys.executable, scripts / "reference.py", engine, str(turn), "--pt", args.pt,
                       "--root", args.root, "--cpu", args.cpu, "--threads", threads, "--count", str(args.count)]
        subprocess.run(command, check=True, env=env)
subprocess.run([sys.executable, scripts / "verify_reference.py", args.export, args.pt,
                "--root", args.root], check=True)
