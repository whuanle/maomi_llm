"""Measure one synchronous client per fresh process, pinned on the two lab hosts."""
import argparse
import os
from pathlib import Path
import random
import subprocess
import sys

windows = os.name == "nt"
if windows:
    import psutil

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from translation import WEIGHTS, PYTHON, REF
    weights = {name: path for name, path in WEIGHTS.items() if name != "qingyi"}
else:
    import linux

    weights = {name: path for name, (path, _) in linux.TRANSLATIONS.items()}
    REF = Path("translation")
    PYTHON = sys.executable


def measure(lab, family, engine, cycle, limit, direction, data=REF / "data"):
    cpus = [0] if family == "marian" else [0, 2, 4, 6]
    if windows:
        psutil.Process().cpu_affinity(cpus)
    else:
        os.sched_setaffinity(0, set(cpus))
    env = dict(os.environ, DOTNET_PROCESSOR_COUNT=str(len(cpus)), DOTNET_TieredCompilation="0",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS=str(len(cpus)), MKL_NUM_THREADS=str(len(cpus)))
    dest = lab / ("api" if direction == "en-zh" else direction) / f"{family}-{cycle}" / engine
    dest.mkdir(exist_ok=True, parents=True)
    if list(dest.glob("*.json")):
        raise FileExistsError(dest)
    if engine == "ct2":
        cmd = [PYTHON, "-B", "-X", "utf8", REF / "converted_cpu.py", family,
               "--clients", "1", "--inter", "1", "--intra", str(len(cpus)),
               "--cpus", ",".join(map(str, cpus)), "--split", "dev", "--pairs", direction,
               "--data", data, "--limit", str(limit), "--rounds", str(cycle), "--warm", "4", "--out", dest]
        if not windows:
            cmd.extend(["--weights", ".", "--converted", "."])
    else:
        rows = (data / f"dev.{direction}.jsonl").read_bytes().splitlines()
        random.Random(20261223 + cycle).shuffle(rows)
        path = dest / "input.jsonl"
        path.write_bytes(b"\n".join(rows[:limit]) + b"\n")
        app = lab / engine / "mt"
        cmd = ["dotnet", app / "Single.dll"] if windows else [app / "Single"]
        cmd.extend([family, weights[family], data / f"warmup.{direction}.jsonl", path, dest / "results.json"])
    print(f"{family} r{cycle} {engine}", flush=True)
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lab", type=Path)
    parser.add_argument("--cycles", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--models", nargs="+", choices=list(weights), default=list(weights))
    parser.add_argument("--engines", nargs="+", default=["base", "candidate", "ct2"])
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--direction", choices=["en-zh", "zh-en"], default="en-zh")
    parser.add_argument("--data", type=Path, default=REF / "data")
    args = parser.parse_args()
    for turn in args.cycles:
        start = turn % len(args.engines)
        for model in args.models:
            if args.direction == "zh-en" and model == "marian":
                continue
            for version in args.engines[start:] + args.engines[:start]:
                measure(args.lab.resolve(), model, version, turn, args.limit, args.direction, args.data)
