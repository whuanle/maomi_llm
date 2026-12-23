"""Compare two independent FP32 builds on the same ordered COCO samples."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(args):
    cpus = list(map(int, args.cpu.split(",")))
    if sys.platform == "win32":
        import psutil
        psutil.Process().cpu_affinity(cpus)
    else:
        os.sched_setaffinity(0, cpus)
    args.out.mkdir(parents=True, exist_ok=False)
    base, current = args.base.resolve(), args.current.resolve()
    static = {str(p): fingerprint(p) for p in (base, current,
              base.parent / "Maomi.LLM.Runtime.Vision.Yolo.dll",
              current.parent / "Maomi.LLM.Runtime.Vision.Yolo.dll", args.model / "yolov8n.onnx")}
    (args.out / "build.json").write_text(json.dumps(dict(sha256=static, cpu=cpus, args=sys.argv), indent=2))
    with (args.out / "trials.csv").open("x", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(["turn", "build", "qos", "workers", "threads", "samples", "fps", "cpu_ms",
                        "p50", "p95", "p99", "allocated", "peak_mib", "hash"])
        for turn in range(args.rounds):
            for workers in map(int, args.workers.split(",")):
                reference = None
                sequence = [("base", base), ("current", current)]
                if turn % 2:
                    sequence.reverse()
                for label, path in sequence:
                    dest = args.out / f"{label}-w{workers}-r{turn}"
                    enabled = args.qos == "both" or (label == "current" and args.qos == "current")
                    env = dict(os.environ, DOTNET_PROCESSOR_COUNT=str(len(cpus)), DOTNET_TieredCompilation="0",
                               MAOMI_YOLO_WINDOWS_HIGH_QOS=str(int(enabled)))
                    cmd = [str(path), str(args.model), "artifacts/coco", f"{args.split}{turn % 3}.txt", str(dest),
                           "managed", str(args.threads), str(workers), str(args.count), ".25", ".45", args.decoder]
                    if path.suffix == ".dll":
                        cmd.insert(0, "dotnet")
                    subprocess.run(cmd, env=env, check=True)
                    report = json.loads((dest / "summary.json").read_bytes())
                    samples = [json.loads(row) for row in (dest / "boxes.jsonl").read_text().splitlines()]
                    results = [(row["File"], row["Boxes"]) for row in samples]
                    if len(results) != args.count or (reference is not None and reference != results):
                        raise ValueError(f"Result mismatch: {dest}")
                    reference = results
                    times = sorted(row["Ms"] for row in samples)
                    percentiles = [times[(args.count * n + 99) // 100 - 1] for n in (50, 95, 99)]
                    table.writerow([turn, label, enabled, workers, args.threads, args.count, report["fps"],
                                    report["cpuMs"] / args.count, *percentiles, report["allocatedBytes"] / args.count,
                                    report["peakBytes"] / 2**20, hashlib.sha256(json.dumps(results).encode()).hexdigest()])
                    stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, default=Path("artifacts/yolov8n"))
    parser.add_argument("--cpu", default="0,2,4,6")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", default="1")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--split", choices=["test","tune"], default="test")
    parser.add_argument("--decoder", choices=["skia","adapter"], default="skia")
    parser.add_argument("--qos", choices=["both","current","none"], default="none")
    run(parser.parse_args())
