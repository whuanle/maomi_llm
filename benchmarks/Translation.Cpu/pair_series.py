"""Compare the public QingYi one-sentence and continuous batch entry points."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

import psutil

from run import HERE, LAB, WEIGHTS, exclusive


def execute(cycle, pair, sizes, split, mask, clients):
    directory = HERE / "paired"
    directory.mkdir(exist_ok=True)
    rows = (HERE / f"reference/data/{split}.{pair}.jsonl").read_bytes().splitlines()
    random.Random(20261223 + cycle).shuffle(rows)
    with tempfile.TemporaryDirectory(dir=LAB) as folder:
        manifest = Path(folder) / "batch.jsonl"
        manifest.write_bytes(b"\n".join(rows) + b"\n")
        expected = None
        for size in sizes:
            name = f"qingyi.{pair}.{split}{len(rows)}.b2.c{clients}.w{min(4,clients//size)}.r{cycle}.size{size}.json"
            dest = directory / name
            if not dest.exists():
                command = ["dotnet", LAB / "batch/bin/Batch/release/Batch.dll", WEIGHTS["qingyi"], manifest,
                           HERE / f"reference/data/warmup.{pair}.jsonl", dest.with_suffix(".tmp"), mask, clients, size]
                subprocess.run(list(map(str, command)), check=True, stdout=subprocess.DEVNULL,
                               env=dict(os.environ, DOTNET_TieredCompilation="0"))
                dest.with_suffix(".tmp").replace(dest)
            raw = json.loads(dest.read_bytes())
            summary = raw["summary"]
            assert summary["permits"] <= mask.bit_count()
            results = [(r["id"], r["output"], r["status"]) for r in raw["results"]]
            if expected is None:
                expected = results
            assert results == expected, name
            print(name, summary["rate"], summary["p95"], summary["budgetPeak"] >> 20, flush=True)


def documents():
    path = HERE / "long"
    for cycle in range(3):
        with exclusive():
            for variant in (("solo", "pair") if cycle % 2 == 0 else ("pair", "solo")):
                out = path / f"{variant}.{cycle}.json"
                if not out.exists():
                    subprocess.run(["dotnet", LAB / f"doc-{variant}/bin/Documents/release/Documents.dll",
                                    WEIGHTS["qingyi"], HERE / "reference/data", out.with_suffix(".tmp"), "4", "85"],
                                   check=True, env=dict(os.environ, DOTNET_TieredCompilation="0"))
                    out.with_suffix(".tmp").replace(out)
                print(out.name, sum(row["ms"] for row in json.loads(out.read_bytes())), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--acceptance-mask", type=int)
    parser.add_argument("--documents", action="store_true")
    parser.add_argument("--clients", type=int, default=8)
    args = parser.parse_args()
    if args.documents:
        documents()
    elif args.acceptance_mask:
        assert args.acceptance_mask & 85 == 0
        for pair in ("en-zh", "zh-en"):
            execute(0, pair, [1, 2, 8], "devtest", args.acceptance_mask, 8)
    else:
        proc = psutil.Process()
        cpus = proc.cpu_affinity()
        proc.cpu_affinity(cpus[-2:])
        subprocess.run(["dotnet", "build", HERE / "Batch", "-c", "Release", "-p:NuGetAudit=false",
                        "-m:2", "-v:q", "--artifacts-path", LAB / "batch"], check=True)
        proc.cpu_affinity(cpus)
        for cycle in range(3):
            sizes = [1, 2, 4, 8]
            for pair in ("en-zh", "zh-en"):
                with exclusive():
                    execute(cycle, pair, sizes[cycle:] + sizes[:cycle], "dev", 85, args.clients)
