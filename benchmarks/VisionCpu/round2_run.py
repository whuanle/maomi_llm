"""Run the final COCO and HTTP matrices serially from a prepared dataset root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import psutil


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def measure(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    cpus = list(map(int, args.cpu.split(",")))
    psutil.Process().cpu_affinity(cpus)
    env = dict(os.environ, DOTNET_PROCESSOR_COUNT=str(len(cpus)), DOTNET_TieredCompilation="0",
               MAOMI_YOLO_WINDOWS_HIGH_QOS=str(int(args.high_qos)))
    model = Path("artifacts/yolov8n")
    apps = [args.bench, args.web]
    inputs = [model / "yolov8n.onnx", *Path("artifacts/coco").glob("*.txt"), Path(__file__)]
    for app in apps:
        if app:
            inputs.append(app)
            inputs.extend(app.parent.glob("Maomi.LLM.*.dll"))
    identity = {str(p): sha(p) for p in inputs}
    (out / "run.json").write_text(json.dumps(dict(command=sys.argv, cpu=cpus,
        high_qos=args.high_qos, sha256=identity), indent=2))

    def run(command):
        print(" ".join(map(str, command)), flush=True)
        subprocess.run(command, env=env, check=True)

    def detect(label, turn, engine, decoder, count, package=model, score=False):
        dest = out / f"{label}-r{turn}"
        command = [args.bench, package, "artifacts/coco", "all0.txt" if score else f"test{turn}.txt",
                   dest, engine, str(len(cpus)), "1", str(count), "0.001" if score else "0.25",
                   "0.70" if score else "0.45", decoder, "5" if decoder == "raw" else "0"]
        if args.bench.suffix == ".dll":
            command.insert(0, "dotnet")
        run(command)
        if json.loads((dest / "summary.json").read_bytes())["samples"] != count:
            raise ValueError(dest)

    def http(label, settings):
        run([sys.executable, Path(__file__).with_name("http_load.py"), args.web, args.web,
             out / label, "--cpu", args.cpu, "--client", args.client, *settings])

    for task in args.tasks.split(","):
        if task == "full":
            detect(task, 0, "managed", "skia", 5000, score=True)
        elif task == "http":
            http("http", ["--slots", "4"])
            http("mixed", ["--slots", "4", "--concurrency", "4,16", "--video", args.clip])
            http("burst", ["--slots", "4", "--concurrency", "48,64", "--count", "240"])
        elif task == "raw":
            for turn in range(3):
                detect("raw", turn, "managed", "raw", 100)
        elif task in ("jpeg", "quant"):
            variants = [("managed", "managed", model), ("ort", "ort", model)]
            if task == "quant":
                variants.extend((name, "ort", args.quant / name) for name in ("qdq", "qdq-head"))
            for turn in range(3):
                for name, engine, package in variants[turn % len(variants):] + variants[:turn % len(variants)]:
                    detect(task + "-" + name, turn, engine, "skia", 1000 if task == "jpeg" else 100, package)
        else:
            raise ValueError(task)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bench", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tasks", default="jpeg")
    parser.add_argument("--cpu", default="0,2,4,6")
    parser.add_argument("--client", default="14,16")
    parser.add_argument("--web", type=Path)
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--quant", type=Path, default=Path("artifacts/round2"))
    parser.add_argument("--high-qos", action="store_true")
    measure(parser.parse_args())
