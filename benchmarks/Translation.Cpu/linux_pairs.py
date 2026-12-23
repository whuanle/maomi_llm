"""Run the public QingYi batch entry point on four Linux CPUs, under the shared lock."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess

from ct2 import exclusive

parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["dev", "devtest"], default="dev")
parser.add_argument("--clients", type=int, choices=[8, 32], default=8)
args = parser.parse_args()
os.chdir(Path(__file__).resolve().parent)
os.sched_setaffinity(0, {0, 1, 2, 3})
os.environ["DOTNET_TieredCompilation"] = "0"
out = Path("out/paired")
out.mkdir(exist_ok=True, parents=True)
sizes = [1, 2, 4, 8] if args.split == "dev" and args.clients == 8 else [2]
for cycle in range(3 if args.split == "dev" else 1):
    for pair in ("en-zh", "zh-en"):
        with exclusive(Path("formal.lock")):
            rows = Path(f"data/{args.split}.{pair}.jsonl").read_bytes().splitlines()
            random.Random(20261223 + cycle).shuffle(rows)
            manifest = Path("batch.jsonl")
            manifest.write_bytes(b"\n".join(rows) + b"\n")
            original = next(Path(f"out/{args.split}").glob(
                f"qingyi.{pair}.{args.split}{len(rows)}.b2.c{args.clients}.*.r{cycle}.base.json"))
            baseline = json.loads(original.read_bytes())
            oracle = [(r["id"], r["status"], r["output"]) for r in baseline["results"]]
            for size in sizes[cycle:] + sizes[:cycle]:
                workers = min(4, args.clients // size)
                path = out / f"qingyi.{pair}.{args.split}{len(rows)}.b2.c{args.clients}.w{workers}.r{cycle}.size{size}.json"
                if not path.exists():
                    temp = path.with_suffix(".tmp")
                    subprocess.run(["pairs/Batch", "qingyi/model.bin", manifest, f"data/warmup.{pair}.jsonl",
                                    temp, "15", str(args.clients), str(size)], check=True, stdout=subprocess.DEVNULL)
                    temp.replace(path)
                data = json.loads(path.read_bytes())
                values = [(r["id"], r["status"], r["output"]) for r in data["results"]]
                assert values == oracle and data["summary"]["permits"] <= 4
                print(path.name, data["summary"]["rate"], data["summary"]["p95"], flush=True)
