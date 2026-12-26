"""Run from the repository root with separate Release builds of Lines.dll."""
import argparse
import json
import os
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser()
for key in ("models", "corpus", "baseline", "candidate", "out"):
    parser.add_argument(key, type=Path)
parser.add_argument("ids", nargs="+")
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--mode", choices=("lines", "check", "pages", "steady"), default="lines")
parser.add_argument("--affinity", default="55")
parser.add_argument("--sessions", nargs="+", type=int, default=[1, 4])
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, DOTNET_TieredCompilation="1")
for model in args.ids:
    reference = None
    for sessions in args.sessions:
        for index in range(args.rounds):
            for version in ("AB" if index % 2 == 0 else "BA"):
                dll = args.baseline if version == "A" else args.candidate
                key = f"{model}.{args.mode}.{sessions}.{index+1}.{version}"
                path = args.out / (key + ".jsonl")
                cmd = ["dotnet", dll, args.models, args.corpus, model, str(sessions), args.mode, args.affinity]
                data = subprocess.check_output(cmd, env=env)
                path.write_bytes(data)
                runs = [json.loads(line) for line in data.splitlines()]
                actual = [r["rows"] if "rows" in r else r["lines"] if "lines" in r else r for r in runs]
                if reference is None:
                    reference = actual
                if actual != reference:
                    raise ValueError("Different predictions: " + key)
                print(key, round(sum(r.get("elapsed", r.get("ms", 0)) for r in runs)), flush=True)
