"""Build JevEmbed variants in private trees. Run one inference process at a time."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round7"))
import run7

lab = run7.lab
run = lab.run
ROOT = lab.root
OUT = ROOT / "artifacts/r8"
PKG = lab.pkg
SHARED = Path("src/Maomi.LLM.Runtime.Embedding.Shared")
BASE = "6c01625"
CANDIDATE = "c263354"
OPTIONS = ["-c", "Release", "-m:4", "-p:NuGetAudit=false", "-p:UseSharedCompilation=false"]
VERSIONS = ("base", "full", "r3", "gqa", "wide", "gate")
DLL = PKG.name + ".dll"


def build(version, snapshot):
    dest = OUT / version
    tree = OUT / ("tree-" + version)
    tree.mkdir(parents=True, exist_ok=False)
    paths = ["global.json", "README.md", "Directory.Build.props", "Directory.Build.targets",
             "src/ModelKernels", "src/Maomi.LLM.Runtime", "src/Maomi.LLM.Runtime.Embedding", str(PKG), str(SHARED)]
    archive = subprocess.check_output(["git", "archive", "--format=zip", BASE, *paths], cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        z.extractall(tree)
    units = [PKG / name for name in ("JevEmbedModel.cs", "JevEmbedProjection.cs", PKG.name + ".csproj",
                                   "JevGqaAttention.cs", "JevWideProjection.cs")]
    if version == "r3":
        for unit in [*units, SHARED / "PackedProjection.cs"]:
            shutil.copyfile(snapshot / unit, tree / unit)
    elif version != "base":
        # Later rounds change both the dispatch and the strings used by the ablation edits.
        archive = subprocess.check_output(["git", "archive", "--format=zip", CANDIDATE,
                                           *(unit.as_posix() for unit in units)], cwd=ROOT)
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            z.extractall(tree)
    if version in ("gqa", "wide", "gate"):
        def edit(name, old, new):
            file = tree / PKG / name
            text = file.read_text("utf8")
            if text.count(old) != 1:
                raise ValueError(old)
            file.write_text(text.replace(old, new), encoding="utf8")
        if version != "gqa":
            edit("JevEmbedModel.cs", "n >= 32 && _gqa", "n > JevEmbedSpec.MaxTokens && _gqa")
        if version != "wide":
            edit("JevEmbedProjection.cs", "rows >= 128 && width", "rows > JevEmbedSpec.MaxTokens && width")
        if version != "gate":
            edit("JevEmbedProjection.cs", "bool fast = cpu.UsesFp32Fma", "bool fast = rows > JevEmbedSpec.MaxTokens")
    if version == "base":
        subprocess.run(["dotnet", "build", HERE.parent, "-p:Candidate=true", *OPTIONS,
                        "--artifacts-path", OUT / "obj-driver", "-o", OUT / "driver"], check=True)
    subprocess.run(["dotnet", "build", tree / PKG, "-f", "net11.0", *OPTIONS,
                    "--artifacts-path", OUT / ("obj-" + version), "-o", dest], check=True)
    for file in (OUT / "driver").iterdir():
        if file.is_file() and not file.name.startswith(PKG.name + "."):
            shutil.copy2(file, dest / file.name)
    files = [*sorted((tree / PKG).glob("*.cs")), tree / PKG / (PKG.name + ".csproj"),
             tree / SHARED / "PackedProjection.cs", tree / SHARED / "BertFloatMath.cs"]
    record = {f.relative_to(tree).as_posix(): run.digest(f) for f in files}
    record["binary"] = run.digest(dest / DLL)
    (OUT / f"{version}.json").write_text(json.dumps(record, indent=2), encoding="utf8")


def tokens(versions):
    if not __debug__:
        raise RuntimeError("Token verification requires assertions")
    lab.audit.exp = run.lab = OUT
    checked = []
    for version in versions:
        # Compile against each private assembly. Internal projection signatures differ.
        probe = OUT / ("probe-" + version)
        subprocess.run(["dotnet", "build", lab.r4 / "Probe.csproj", f"-p:Base={OUT/version}",
                        *OPTIONS, "--artifacts-path", OUT / ("obj-probe-" + version), "-o", probe], check=True)
        shutil.copytree(probe, OUT / "probe", dirs_exist_ok=True)
        for model in run.models[10:]:
            paths = [OUT / f"{version}-{model}-{mode}-w4c8-r0-compare" for mode in ("doc", "query")]
            counts = {row["key"]: int(row["tokens"]) for path in paths
                      for row in lab.audit.read(Path(str(path) + ".csv"))}
            inputs = [Path(str(p) + ".tsv") for p in paths]
            checked.extend(lab.audit.check_tokens(model, [version], inputs, counts))
    lab.audit.emit("tokenizer.csv", checked)


def measure(tag, variants, rounds, packed):
    run7.exp = lab.exp = OUT
    run7.select_inputs()
    run.out = OUT / tag
    run.out.mkdir(exist_ok=False)
    for name in ("query-en.json", "doc-en.json", "warm-en.json"):
        shutil.copyfile(run.lab / name, OUT / name)
    run.lab = OUT
    for r in range(rounds):
        for i, model in enumerate(run.models[10:]):
            for j, mode in enumerate(("doc", "query")):
                offset = (i + j + r) % len(variants)
                for v in variants[offset:] + variants[:offset]:
                    psutil.cpu_percent(percpu=True)
                    run.execute(model, mode, v, 4, 8, r, mask="55",
                                flags=["packed"] if packed else [], tag="-" + tag)
                    cpu = psutil.cpu_percent(percpu=True)
                    with (run.out / "system.csv").open("a", newline="") as f:
                        csv.writer(f).writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), "55", v, model, mode, r, *cpu])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "measure", "tokens"])
    parser.add_argument("versions", nargs="+", choices=VERSIONS)
    parser.add_argument("--snapshot", type=Path, default=Path("G:/maomi-cpu-1226-embed"))
    parser.add_argument("--tag", choices=("compare", "split", "default"), default="compare")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    os.environ["DOTNET_PROCESSOR_COUNT"] = "4"
    psutil.Process().cpu_affinity([0, 2, 4, 6])
    if args.action == "tokens":
        tokens(args.versions)
    elif args.action == "build":
        for name in args.versions:
            build(name, args.snapshot)
    else:
        measure(args.tag, args.versions, args.rounds, args.tag != "default")
