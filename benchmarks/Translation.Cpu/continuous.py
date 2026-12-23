"""Isolate the QingYi continuous batching experiment. No changes to production assemblies."""
import json
import os
from pathlib import Path
import random
import shutil
import subprocess

import psutil

from run import HERE, LAB, WEIGHTS, exclusive

BUILD = LAB / "continuous"
OUTPUT = HERE / "continuous-final"


def build():
    src = HERE.parents[1] / "src"
    family = src / "Maomi.LLM.Runtime.Translation.QingYi"
    BUILD.mkdir(exist_ok=True)
    for path in family.glob("*.cs"):
        code = path.read_text(encoding="utf-8-sig")
        (BUILD / path.name).write_text(code, encoding="utf8")
    for path in (HERE / "Continuous").glob("*.cs"):
        shutil.copyfile(path, BUILD / path.name)
    shutil.copyfile(src / "ModelKernels/ParallelProjection.cs", BUILD / "ParallelProjection.cs")
    (BUILD / "Continuous.csproj").write_text(f"""<Project Sdk="Microsoft.NET.Sdk">
<PropertyGroup>
<OutputType>Exe</OutputType><TargetFramework>net11.0</TargetFramework>
<AllowUnsafeBlocks>true</AllowUnsafeBlocks><ImplicitUsings>enable</ImplicitUsings><Nullable>enable</Nullable>
</PropertyGroup>
<ItemGroup><ProjectReference Include="{src}/Maomi.LLM.Runtime/Maomi.LLM.Runtime.csproj"/></ItemGroup>
</Project>""", encoding="utf8")
    subprocess.run(["dotnet", "build", BUILD, "-c", "Release", "--artifacts-path", LAB / "continuous-build",
                    "-p:NuGetAudit=false", "-m:2", "-v:q"], check=True)


def compare():
    data = HERE / "reference/data"
    OUTPUT.mkdir(exist_ok=True)
    runner = LAB / "continuous-build/bin/Continuous/release/Continuous.dll"
    manifest = BUILD / "sample.jsonl"
    for cycle in range(3):
        items = (data / "tune.en-zh.jsonl").read_bytes().splitlines()
        random.Random(20261223 + cycle).shuffle(items)
        manifest.write_bytes(b"\n".join(items) + b"\n")
        configurations = [("single", 4), ("group", 4), ("group", 2), ("group", 1)]
        gold = None
        with exclusive():
            for kind, workers in configurations[cycle:] + configurations[:cycle]:
                path = OUTPUT / f"{kind}.w{workers}.r{cycle}.json"
                if not path.exists():
                    result = subprocess.check_output(["dotnet", runner, WEIGHTS["qingyi"], data / "warmup.en-zh.jsonl",
                                                      manifest, str(workers), kind],
                                                     env=dict(os.environ, DOTNET_TieredCompilation="0"), timeout=90)
                    path.write_bytes(result)
                report = json.loads(path.read_bytes())
                stats = report["summary"]
                results = [(row["id"], row["result"]) for row in report["results"]]
                assert stats["success"] == 40 and stats["permits"] <= 4
                if gold is None:
                    gold = results
                assert results == gold, path
                print(path.name, stats["rate"], stats["p95"], stats["cpuMs"], flush=True)


if __name__ == "__main__":
    process = psutil.Process()
    process.cpu_affinity([16, 17])
    build()
    process.cpu_affinity([0, 2, 4, 6])
    compare()
