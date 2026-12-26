"""From a private Linux staging directory. Use the same managed DLLs in a self-contained x64 host."""
import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
MODELS = {"small100": "small100/model.safetensors",
          "m2m100": "maomi-m2m100-f32/model.safetensors",
          "marian-f32": "opus-mt-en-zh/gguf/maomi-marian-en-zh-f32.gguf"}


def runtime(version):
    binary = ROOT / version
    if not (binary / "Runner.dll").is_file():
        raise FileNotFoundError(binary)
    for entry in (ROOT / "release").iterdir():
        if entry.is_file() and not (binary / entry.name).exists():
            shutil.copy2(entry, binary / entry.name)
    host = binary / "Runner"
    host.chmod(0o700)
    return host


def execute(model, version, directory, split, cycle, clients, sessions):
    family = model.split("-")[0]
    env = dict(os.environ, DOTNET_TieredCompilation="0", PYTHONPATH=str(ROOT / "env"))
    if version == "ct2":
        path = directory / split / f"{family}.float32.{split}.en-zh.{40 if split == "tune" else 100}.batch8.w1x4.c8.r{cycle}.json"
        command = [sys.executable, "-B", ROOT / "converted_batch.py", "--model", family, "--weights", ROOT,
                   "--converted", ROOT, "--out", directory, "--split", split, "--cycle", cycle,
                   "--lock", ROOT / "ct2.lock", "--config", 8, 1, 4, "--cpus", "0,2,4,6"]
        if not path.exists():
            subprocess.run(list(map(str, command)), cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL)
    else:
        data = ROOT / "data"
        rows = (data / f"{split}.en-zh.jsonl").read_bytes().splitlines()
        random.Random(20261223 + cycle).shuffle(rows)
        path = directory / f"{model}.en-zh.{split}{len(rows)}.b1.c{clients}.w{sessions}.r{cycle}.{version}.json"
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
                manifest = Path(tmp) / f"{split}.jsonl"
                manifest.write_bytes(b"\n".join(rows) + b"\n")
                result = Path(tmp) / "result.json"
                command = [runtime(version), family, ROOT / MODELS[model], manifest, data / "warmup.en-zh.jsonl",
                           result, str(clients), str(sessions), "85", "1", "4"]
                if version == "r5final":
                    command.append("pool")
                subprocess.run(list(map(str, command)), cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL)
                result.replace(path)
    report = json.loads(path.read_bytes())
    meta = report["summary"]
    if meta["count"] != meta["success"] or meta["affinity"] != 85:
        raise ValueError(path)
    print(path.name, round(meta["rate"], 3), round(meta["p95"]), round(meta["busyCores"], 2), flush=True)
    return [(r["id"], r["status"], r["output"]["ids"], r["output"]["text"]) for r in report["results"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--versions", nargs="+", default=["r4final", "r5final", "ct2", "r5oldpool", "r5pool"])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--split", choices=["tune", "dev"], default="dev")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("--sessions", type=int, default=8)
    args = parser.parse_args()
    if "ct2" in args.versions and (args.clients != 8 or args.sessions != 8):
        parser.error("CT2 comparison requires eight callers and eight native sessions")
    dest = ROOT / "results" / args.folder
    dest.mkdir(exist_ok=True, parents=True)
    for cycle in range(args.rounds):
        start = cycle % len(args.models)
        for model in args.models[start:] + args.models[:start]:
            base = None
            idx = cycle % len(args.versions)
            for version in args.versions[idx:] + args.versions[:idx]:
                rows = execute(model, version, dest, args.split, cycle, args.clients, args.sessions)
                if version != "ct2":
                    if base is not None and rows != base:
                        raise ValueError((model, version, "output mismatch"))
                    base = rows
