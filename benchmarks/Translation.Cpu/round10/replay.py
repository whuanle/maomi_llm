"""Replay CommunityCpu FLORES cases, rotating the old/new/CT2 order per round."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import psutil

ROOT = Path(__file__).resolve().parents[3]
DRIVER = ROOT / "benchmarks/Translation.Cpu/Runner"
REF = DRIVER.parent / "reference"
FAMILIES = ("marian", "small100", "m2m100")
ENGINES = ("baseline", "filtered", "ct2")


def build(out):
    # Compile exactly the community driver, changing only adapter selection and reporting.
    source = (DRIVER / "Program.cs").read_text(encoding="utf8")
    if source.count(".BatchedAdapter") != 6:
        raise ValueError("Check driver adapter selection")
    generated = out / "driver"
    generated.mkdir(parents=True, exist_ok=True)
    (generated / "Program.cs").write_text(source.replace(".BatchedAdapter", ".FilteredAdapter"), encoding="utf8")
    project = (DRIVER / "Runner.csproj").read_text(encoding="utf8")
    (generated / "Runner.csproj").write_text(project, encoding="utf8")
    subprocess.run(["dotnet", "build", generated, "-c", "Release", "-m:2", "-p:NuGetAudit=false",
                    "-p:ImplicitUsings=enable", "-p:Nullable=enable", "-v:q",
                    "-p:PackedM2M=true", "-p:PackedMarian=true", "-p:BatchedMarian=true", "-p:BatchedM2M=true",
                    f"-p:SourceRootDir={ROOT / 'src'}", "-o", out / "bin"], check=True)


def run(lab, dest, out, family, turn, engine):
    layout = "pool" if family == "marian" else "maomi"
    folder = lab / "translation" / f"{family}-en-zh"
    prefix = "ct2" if engine == "ct2" else layout
    cmd = json.loads((folder / f"{prefix}-{turn}/command.json").read_bytes())["args"]
    dest.mkdir(parents=True, exist_ok=False)
    if engine == "ct2":
        cmd[4] = str(REF / "converted_batch.py")
        cmd[cmd.index("--out") + 1] = str(dest)
    else:
        if engine == "filtered":
            cmd[1] = str(out / "bin/Runner.dll")
        cmd[5] = str(REF / "data/warmup.en-zh.jsonl")
        cmd[6] = str(dest / "results.json")
    (dest / "command.json").write_text(json.dumps(cmd, indent=2), encoding="utf8")
    with (dest / "log.txt").open("wb") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True,
                       env=dict(os.environ, DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0",
                                OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1"))


def measure(lab, out, family, turn):
    lock = lab / "formal.lock"
    dest = out / f"{family}-{turn}"
    order = ENGINES[turn:] + ENGINES[:turn]
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            time.sleep(0.25)
    try:
        for engine in order:
            run(lab, dest / engine, out, family, turn, engine)
            print(family, turn, engine, flush=True)
    finally:
        lock.rmdir()
    time.sleep(1)


def verify(lab, out, family, turn):
    folder = out / f"{family}-{turn}"
    ids = [json.loads(line)["id"] for line in (lab / f"dev-en-zh-{turn}.jsonl").read_bytes().splitlines()]
    if len(ids) != 100 or len(set(ids)) != 100:
        raise ValueError("Invalid FLORES input")
    layout = "pool" if family == "marian" else "maomi"
    original = lab / "translation" / f"{family}-en-zh" / f"{layout}-{turn}/results.json"
    previous = json.loads(original.read_bytes())
    fields = ("text", "ids", "sourceTokens", "inputTokens", "generated", "limit")
    reference = [[r["output"][key] for key in fields] for r in previous["results"]]
    for engine in ENGINES:
        report, = [p for p in (folder / engine).rglob("*.json") if p.name != "command.json"]
        obj = json.loads(report.read_bytes())
        s = obj["summary"]
        rows = obj["results"]
        if (s["family"], s["affinity"], s["cores"], s["clients"], s["success"]) != (family, 85, 4, 8, 100):
            raise ValueError(s)
        if engine == "ct2":
            if (s["ct2"], s["computeType"], s["batchSize"], s["intra"], s["workers"]) != ("4.9.3", "float32", 8, 4, 1):
                raise ValueError(s)
        else:
            expected = "FilteredAdapter" if engine == "filtered" else "BatchedAdapter"
            if s["adapter"] != expected or s["remainingBudget"] or max(s["permitPeaks"]) > 4:
                raise ValueError(s)
            if engine == "baseline" and s["assembly"] != previous["summary"]["assembly"]:
                raise ValueError("The baseline binary changed")
        if [r["id"] for r in rows] != ids or any(r["status"] != "ok" for r in rows):
            raise ValueError(report)
        outputs = [[r["output"][key] for key in fields] for r in rows]
        if outputs != reference:
            raise ValueError(f"{report} changed translation or generated IDs")
        long_rows = [r["ms"] for r in rows if r["output"]["generated"] > 40]
        yield dict(family=family, turn=turn, engine=engine, rate=s["rate"], p50=s["p50"], p95=s["p95"],
                   cpu_ms=s["cpuMs"] / 100, peak_mib=s["peak"] / 2**20, load_ms=s["loadMs"],
                   first_ms=s["firstMs"], success=s["success"], assembly=s["assembly"],
                   long_count=len(long_rows), long_total_ms=sum(long_rows),
                   outputs=sha256(json.dumps(outputs).encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--lab", type=Path, default=Path("G:/community-cpu-1227"))
    parser.add_argument("--mode", choices=("all", "build", "run", "verify"), default="all")
    parser.add_argument("--turns", type=int, nargs="+", choices=range(3), default=range(3))
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    args = parser.parse_args()
    output = args.out.resolve()
    if len(set(args.turns)) != len(args.turns) or len(set(args.families)) != len(args.families):
        parser.error("Select each model and turn once")
    if args.mode in ("all", "build") and any(output.glob("*-*/filtered/command.json")):
        parser.error("Choose a new output directory to build a different binary")
    if args.mode in ("all", "run") and any(
            (output / f"{model}-{cycle}").exists() for model in args.families for cycle in args.turns):
        parser.error("Use --mode verify for existing reports or run in a fresh directory")
    if args.mode in ("all", "build"):
        build(output)
    if args.mode != "build":
        psutil.Process().cpu_affinity([0, 2, 4, 6])
        rows = []
        for cycle in args.turns:
            for model in args.families:
                if args.mode != "verify":
                    measure(args.lab, output, model, cycle)
                for row in verify(args.lab, output, model, cycle):
                    rows.append(row)
                    print(model, row["engine"], round(row["rate"], 2), round(row["p95"]), flush=True)
        complete = len(args.families) == len(FAMILIES) and len(args.turns) == 3
        subset = "-".join(args.families) + "-" + "".join(map(str, args.turns))
        report = output / ("rounds.csv" if complete else f"rounds-{subset}.csv")
        with tempfile.TemporaryDirectory(dir=output) as temp:
            temporary = Path(temp) / "rounds.csv"
            with temporary.open("w", newline="", encoding="utf8") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(report)
