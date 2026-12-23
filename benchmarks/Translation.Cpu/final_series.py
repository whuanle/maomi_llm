"""Recheck release and reference in alternating order under the same exclusive lease."""
import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from run import HERE, LAB, WEIGHTS, exclusive


def native(manifest, pair, clients, cycle, build):
    out = HERE / "final"
    target = out / f"qingyi.{pair}.dev100.b2.c{clients}.w{min(clients, 4)}.r{cycle}.{build}.json"
    if target.exists():
        return
    command = ["dotnet", LAB / build / "bin/Runner/release/Runner.dll", "qingyi", WEIGHTS["qingyi"],
               manifest, HERE / f"reference/data/warmup.{pair}.jsonl", target.with_suffix(".tmp"),
               clients, min(clients, 4), 85, 2, 4]
    subprocess.run(list(map(str, command)), env=dict(os.environ, DOTNET_TieredCompilation="0"),
                   check=True, stdout=subprocess.DEVNULL)
    target.with_suffix(".tmp").replace(target)
    data = json.loads(target.read_bytes())["summary"]
    print(target.name, data["success"], data["rate"], data["p95"], flush=True)


def reference(pair, clients, cycle):
    inter = 1 if clients == 1 else 4
    intra = 4 // inter
    out = HERE / "final"
    if (out / f"ct2.dev.{pair}.b2.w{inter}x{intra}.c{clients}.r{cycle}.json").exists():
        return
    subprocess.run([sys.executable, "-B", HERE / "reference/ct2.py", "--fifo", "--out", out, "--cpus", "0,2,4,6",
                    "--inter", str(inter), "--intra", str(intra), "--pairs", pair, "--clients", str(clients),
                    "--rounds", str(cycle), "--split", "dev"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clients", type=int, nargs="+", default=[8, 1, 32])
    args = parser.parse_args()
    (HERE / "final").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LAB) as temp:
        manifest = Path(temp) / "dev.jsonl"
        for clients in args.clients:
            for pair in ("en-zh", "zh-en"):
                rows = (HERE / f"reference/data/dev.{pair}.jsonl").read_text(encoding="utf8").splitlines()
                with exclusive():
                    for cycle in range(3):
                        samples = list(rows)
                        random.Random(20261223 + cycle).shuffle(samples)
                        manifest.write_text("\n".join(samples) + "\n", encoding="utf8")
                        order = ["base", "release", "ct2"]
                        for tag in order[cycle:] + order[:cycle]:
                            if tag == "ct2":
                                reference(pair, clients, cycle)
                            else:
                                native(manifest, pair, clients, cycle, tag)
