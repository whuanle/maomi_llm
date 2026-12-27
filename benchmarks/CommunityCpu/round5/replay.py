"""Run one model per process with aligned first-result and steady-state measurements."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

WINDOWS = sys.platform == "win32"
if WINDOWS:
    import psutil
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from matrix import LAB, CPUS, ENV, HERE
    from embedding import models, lab, root, REFERENCE_PY
    psutil.Process().cpu_affinity(CPUS)
    WORK = LAB / "r5/win"
    REFERENCE = HERE / "embedding.py"
    ENV["PYTHONPATH"] = str(lab / "py")
else:
    from linux import ROOT, models
    WORK = ROOT
    root = ROOT / "models"
    REFERENCE = ROOT / "embedding.py"
    REFERENCE_PY = sys.executable
    ENV = os.environ.copy()
    ENV["PYTHONPATH"] = os.pathsep.join([str(ROOT / "env"), str(ROOT / "embedding")])

ENV["DOTNET_ReadyToRun"] = "1"
ENGINES = {
    None: ["base", "ort", "hybrid", "aot", "jit"],
    "jit": ["base", "ort", "jit-tiered", "base-tiered", "jit"],
    "aot": ["base-aot", "ort", "aot"],
    "half": ["jit-tiered", "ort", "half-tiered"],
}


def prepare_inputs(model, turn, workers, repeat, work=WORK):
    inputs = (LAB / "embedding" / model / f"query{workers}" / f"maomi-{turn}" / "input.tsv"
              if WINDOWS else ROOT / "queries" / f"{model}-{turn}.tsv")
    if repeat == 1:
        return inputs
    rows = [line.split("\t") for line in inputs.read_text().splitlines()]
    warm = [line for line in rows if line[0] == "warm"]
    data = [line for line in rows if line[0] != "warm"]
    if len(warm) != 10 or len(data) != 100:
        raise ValueError(inputs)
    target = work / f"{model}-query{workers}-{turn}-x{repeat}.tsv"
    with target.open("w", encoding="ascii") as stream:
        for key, text in warm:
            print(key, text, sep="\t", file=stream)
        for i in range(repeat):
            for key, text in data:
                print(f"{i}-{key}", text, sep="\t", file=stream)
    return target


def execute(dest, model, version, turn, workers, inputs, work=WORK):
    tiered = version.endswith("-tiered")
    version = version.removesuffix("-tiered")
    env = ENV | {"DOTNET_TieredCompilation": "1" if tiered else "0"}
    dest.mkdir(parents=True, exist_ok=True)
    if version in ("ort", "ov"):
        cmd = [REFERENCE_PY, "-B", REFERENCE, "ref", dest, model, "query", turn, workers, version, inputs]
    else:
        folder = work if WINDOWS or version.endswith("aot") else work / "managed"
        exe = folder / version / ("Embedding.Cpu.exe" if WINDOWS else "Embedding.Cpu")
        cmd = [exe, model, root / model / "model.safetensors", inputs, workers, workers,
               dest / "output", "55", "packed", "startup"]
    cmd = list(map(str, cmd))
    receipt = dest / "command.json"
    files = [inputs, Path(cmd[0])]
    if version in ("ort", "ov"):
        files.append(REFERENCE)
    elif not version.endswith("aot"):
        files.extend([folder / version / "Embedding.Cpu.dll", *(folder / version).glob("Maomi.*.dll")])
    identity = dict(args=cmd, sha256={file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files})
    if tiered:
        identity["tiered"] = True
    if (dest / "done").exists():
        recorded = json.loads(receipt.read_bytes())
        if any(recorded.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Run identity changed in {dest}, use a fresh output directory")
        return
    print(dest.relative_to(work), flush=True)
    with (dest / "run.log").open("wb") as log:
        launch_ticks = time.time_ns() // 100
        result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        print((dest / "run.log").read_bytes()[-1600:].decode(errors="replace"), flush=True)
        result.check_returncode()
    with (dest / "output.startup.csv").open() as stream:
        first, = csv.DictReader(stream)
    if int(first["firstUtcTicks"]) <= launch_ticks:
        raise ValueError("Invalid launch interval")
    receipt.write_text(json.dumps(dict(identity, launch_ticks=launch_ticks), indent=2))
    (dest / "done").touch()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", choices=("jit", "aot", "half"), help="Select a round 6 comparison")
    parser.add_argument("--indices", type=int, nargs="+", default=range(6))
    parser.add_argument("--turns", type=int, nargs="+", choices=range(6), default=range(6))
    parser.add_argument("--workers", type=int, nargs="+", choices=(1, 4), default=(4, 1))
    parser.add_argument("--output", default="results")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat the timed queries within each process")
    args = parser.parse_args()
    if args.repeat < 1 or (args.repeat > 1 and args.output == "results"):
        parser.error("Use a positive repeat count and a separate output directory for long runs")
    work = LAB / "r6/win" if WINDOWS and args.pair else WORK
    engines = ENGINES[args.pair] + (["ov"] if WINDOWS else [])
    for trial in args.turns:
        turn = trial % 3
        for workers in args.workers:
            for index in args.indices:
                model = models[index]
                inputs = prepare_inputs(model, turn, workers, args.repeat, work)
                folder = work / args.output / f"query{workers}" / model
                offset = (index + 2 * turn) % len(engines)
                order = engines[offset:] + engines[:offset]
                if trial >= 3:
                    order.reverse()
                if WINDOWS:
                    lock = LAB / "formal.lock"
                    while True:
                        try:
                            lock.mkdir()
                            break
                        except FileExistsError:
                            time.sleep(.5)
                try:
                    for engine in order:
                        execute(folder / f"{engine}-{trial}", model, engine, turn, workers, inputs, work)
                finally:
                    if WINDOWS:
                        lock.rmdir()


if __name__ == "__main__":
    main()
