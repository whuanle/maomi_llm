"""Alternate translated F32 references with native builds on one set of four cores."""
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from run import HERE, LAB, WEIGHTS, exclusive

OUTPUT = HERE / "light-final"
DATA = HERE / "reference/data"
CHOICES = HERE / "reference/formal/converted-choices.json"


def execute(model, build, cycle, manifest):
    family = model.split("-")[0]
    if build == "ct2":
        inter, intra = json.loads(CHOICES.read_bytes())[family]
        subprocess.run([sys.executable, "-B", HERE / "reference/converted_cpu.py", family,
                        "--split", "dev", "--pairs", "en-zh", "--rounds", str(cycle),
                        "--cpus", "0,2,4,6", "--clients", "8", "--inter", str(inter),
                        "--intra", str(intra), "--out", OUTPUT], check=True)
        return
    out = OUTPUT / f"{model}.en-zh.dev100.b2.c8.w4.r{cycle}.{build}.json"
    if out.exists():
        return
    command = ["dotnet", LAB / build / "bin/Runner/release/Runner.dll", family, WEIGHTS[model],
               manifest, DATA / "warmup.en-zh.jsonl", out.with_suffix(".tmp"), 8, 4, 85, 2, 4]
    subprocess.run(list(map(str, command)), check=True, env=dict(os.environ, DOTNET_TieredCompilation="0"),
                   stdout=subprocess.DEVNULL)
    out.with_suffix(".tmp").replace(out)
    result = json.loads(out.read_bytes())["summary"]
    print(out.name, result["success"], result["rate"], result["p95"], flush=True)


def run(models):
    OUTPUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LAB) as folder:
        manifest = Path(folder) / "dev.jsonl"
        for cycle in range(3):
            rows = (DATA / "dev.en-zh.jsonl").read_bytes().splitlines()
            random.Random(20261223 + cycle).shuffle(rows)
            manifest.write_bytes(b"\n".join(rows) + b"\n")
            for model in models:
                builds = ["base", "release"]
                if model in ("marian-f32", "small100", "m2m100"):
                    builds.append("ct2")
                offset = cycle % len(builds)
                with exclusive():
                    for name in builds[offset:] + builds[:offset]:
                        execute(model, name, cycle, manifest)


if __name__ == "__main__":
    run(sys.argv[1:] or ["marian-f16", "marian-q8_0", "marian-f32", "small100", "m2m100"])
