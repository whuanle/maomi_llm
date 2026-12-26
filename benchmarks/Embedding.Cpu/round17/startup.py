"""Measure JevEmbed startup with a shared .NET 11 probe and two runtime assemblies."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from round16 import compare as previous  # noqa: E402

r14 = previous.r14
MODELS = tuple(previous.CACHE)
MODES = ("mapped", "fp32", "gguf", "components")
APP = "Maomi.LLM.JevEmbed.Tests.dll"
KEY = "06b4e01fb57f1cbbc4a88978eb07381e0c382efa0d41588e5c8134ac95e3f51f"


def schedule():
    for run in range(3):
        for i, mode in enumerate(MODES):
            for j, model in enumerate(MODELS):
                for build in ("base", "new")[::(-1 if (i + j + run) % 2 else 1)]:
                    yield model, mode, run, build


def run(args):
    previous.check_cache(args.cache)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp, (args.output / "startup.jsonl").open("x", encoding="ascii", newline="\n") as out:
        for tag in ("base", "new"):
            folder = Path(temp) / tag
            shutil.copytree(args.probe, folder)
            if tag == "base":
                shutil.copyfile(args.base, folder / r14.DLL)
        for model, mode, index, tag in schedule():
            app = Path(temp) / tag / APP
            meta = dict(model=model, mode=mode, run=index, tag=tag, hashes=r14.app_hashes(app))
            raw = subprocess.check_output(["dotnet", app, args.models, args.gguf, args.cache, args.inputs, model, mode],
                                          env=dict(os.environ, **r14.ENV), text=True)
            rows = list(csv.DictReader(raw.splitlines()))
            print(json.dumps(dict(**meta, rows=rows)), file=out, flush=True)
            print(model, mode, index, tag, *(x["ms"] for x in rows), flush=True)
    previous.check_cache(args.cache)


def summarize(folder, collect=False):
    records = [json.loads(x) for x in (folder / "startup.jsonl").read_bytes().splitlines()]
    with ZipFile(r14.HERE / "records.zip") as z:
        references = {x["model"]: x for x in r14.r10.rows(z.read("vectors.csv"))
                      if x["key"] == KEY and x["run"] == "0"}
    runs, probes, libs, vectors, budgets = {}, set(), {}, {}, {}
    for job, item in zip(schedule(), records, strict=True):
        model, mode, index, tag = job
        if tuple(item[k] for k in ("model", "mode", "run", "tag")) != job:
            raise ValueError(job)
        hashes = item["hashes"]
        probes.add(hashes[APP])
        if (set(hashes) != {APP, r14.DLL} or not all(map(r14.valid_digest, hashes.values()))
                or libs.setdefault(tag, hashes[r14.DLL]) != hashes[r14.DLL]):
            raise ValueError("Build drift")
        parts = mode == "components"
        phases = ("source", "sidecar", "tokenizer") if parts else ("load", "first")
        metrics = {}
        for phase, row in zip(phases, item["rows"], strict=True):
            ms, alloc, private = float(row["ms"]), int(row["allocated"]), int(row["privateBytes"])
            budget = int(row["controlled"])
            if (row["phase"] != phase or not 0 < ms < math.inf or min(alloc, private, int(row["workingSet"])) <= 0
                    or (budget != 0 if parts else budget <= 0)
                    or budgets.setdefault((model, mode, phase), budget) != budget):
                raise ValueError(row)
            metrics[phase + "Ms"] = ms
            if phase == "first":
                digest = row["sha256"]
                if not r14.valid_digest(digest) or vectors.setdefault((model, mode), digest) != digest:
                    raise ValueError("First document changed")
                if mode != "gguf" and digest != references[model]["baseSha256" if mode == "fp32" else "newSha256"]:
                    raise ValueError("Unexpected Safetensors vector")
                metrics["totalMs"] = metrics["loadMs"] + ms
            elif row["sha256"]:
                raise ValueError(row)
            if phase in ("tokenizer", "load"):
                metrics["allocatedMiB"] = alloc / 2**20
                metrics["privateMiB"] = private / 2**20
        runs.setdefault((model, mode, tag), []).append(metrics)
    if len(probes) != 1 or len(set(libs.values())) != 2:
        raise ValueError("Expected one probe with two different JevEmbed assemblies")
    rows = []
    for model in MODELS:
        for mode in MODES:
            a, b = (runs[model, mode, tag] for tag in ("base", "new"))
            for k in a[0]:
                old, new = (median(x[k] for x in series) for series in (a, b))
                rows.append(dict(model=model, mode=mode, metric=k, base=round(old, 4), new=round(new, 4),
                                 changePct=round(100 * (new / old - 1), 2),
                                 lower=sum(y[k] < x[k] for x, y in zip(a, b, strict=True))))
    path = folder / "startup.csv"
    if collect:
        path.write_bytes(r14.csv_bytes(rows))
    if path.read_bytes().replace(b"\r\n", b"\n") != r14.csv_bytes(rows):
        raise ValueError("Summary drift")
    print("PASS", len(records), "processes,", len(vectors), "matching model/mode vectors")
    return libs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="Previous JevEmbed runtime assembly")
    parser.add_argument("--probe", type=Path, default=HERE / "probe/bin/Release/net11.0")
    parser.add_argument("--inputs", type=Path, default=r14.WORK / "inputs")
    parser.add_argument("--cache", type=Path, default=previous.WORK / "final-cache")
    parser.add_argument("--models", type=Path, default=Path("G:/embed-lab/models"))
    parser.add_argument("--gguf", type=Path, default=Path("G:/models/maomi-bench"))
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if args.base:
        run(args)
    summarize(args.output, collect=bool(args.base))
