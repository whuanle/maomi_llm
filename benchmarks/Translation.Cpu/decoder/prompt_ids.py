"""Compare native prompt IDs from both compiled model versions with publisher tokenizers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import psutil

from batch import FAMILIES, HERE, LAB, WEIGHTS

REFERENCE = HERE.parent / "reference"
PROJECT = """<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <TargetFramework>net11.0</TargetFramework>
    <OutputType>Exe</OutputType>
    <ImplicitUsings>enable</ImplicitUsings>
    <AssemblyName>Maomi.LLM.{family}.Tests</AssemblyName>
    <DefineConstants>{symbol}</DefineConstants>
  </PropertyGroup>
  <ItemGroup>
    <Reference Include="Maomi.LLM.Runtime">
      <HintPath>lib/Maomi.LLM.Runtime.dll</HintPath>
    </Reference>
    <Reference Include="Maomi.LLM.Runtime.Translation.{family}">
      <HintPath>lib/Maomi.LLM.Runtime.Translation.{family}.dll</HintPath>
    </Reference>
  </ItemGroup>
</Project>
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifests(target):
    paths = sorted((REFERENCE / "data").glob("dev.*.jsonl"))
    if len(paths) != 10:
        raise ValueError("Expected the ten dev directions.")
    paths.extend(REFERENCE / f"data/devtest.{pair}.jsonl" for pair in ("en-zh", "zh-en"))
    groups = {}
    with target.open("wb") as stream:
        for path in paths:
            lines = path.read_bytes().splitlines()
            if len(lines) != (1012 if path.name.startswith("devtest.") else 100):
                raise ValueError(f"Incomplete corpus: {path}")
            for line in lines:
                identifier = json.loads(line)["id"]
                if identifier in groups:
                    raise ValueError(f"Duplicate id: {identifier}")
                groups[identifier] = path.stem
                stream.write(line + b"\n")
    return groups


def check_model(workspace, model, library, manifest, groups, expected):
    family = FAMILIES[model]
    workspace.mkdir()
    lib = workspace / "lib"
    lib.mkdir()
    names = ["Maomi.LLM.Runtime.dll", f"Maomi.LLM.Runtime.Translation.{family}.dll"]
    for name in names:
        shutil.copyfile(library / name, lib / name)
    project = workspace / "PromptIds.csproj"
    project.write_text(PROJECT.format(family=family, symbol=model.upper()), encoding="utf8")
    shutil.copyfile(HERE / "PromptIds.cs", workspace / "PromptIds.cs")
    output = workspace / "out"
    subprocess.run(["dotnet", "build", project, "-c", "Release", "-o", output, "-m:1",
                    "-p:UseSharedCompilation=false", "-p:NuGetAudit=false", "-v:q"], check=True)
    hashes = {name: digest(output / name) for name in names}
    if any(hashes[name] != digest(library / name) for name in names):
        raise ValueError("The probe did not use the requested assemblies.")
    program = output / f"Maomi.LLM.{family}.Tests.dll"
    raw = subprocess.check_output(["dotnet", program, WEIGHTS[model], manifest])
    totals = {}
    differences = []
    for identifier, line in zip(groups, raw.splitlines(), strict=True):
        observed = json.loads(line)
        group = totals.setdefault(groups[identifier], dict(count=0, raw=0, input=0, inputIdsSha256=0))
        group["count"] += 1
        for field in ("raw", "input", "inputIdsSha256"):
            group[field] += int(observed[field] == expected[identifier][field])
        if observed != expected[identifier]:
            differences.append(dict(expected=expected[identifier], observed=observed))
    print(model, library.name, "mismatches", len(differences), flush=True)
    return dict(assemblies=hashes, groups=totals, mismatches=differences)


def compare(args, scratch):
    manifest = scratch / "inputs.jsonl"
    groups = manifests(manifest)
    results = {}
    for model in FAMILIES:
        files = [REFERENCE / f"lengths/{model}.jsonl", REFERENCE / f"lengths/devtest/{model}.jsonl",
                 REFERENCE / f"lengths/devtest/{model}.zh-en.jsonl"]
        rows = [json.loads(line) for path in files for line in path.read_bytes().splitlines()]
        expected = {row["id"]: row for row in rows}
        if len(expected) != len(rows) or groups.keys() != expected.keys():
            raise ValueError(f"Publisher manifest mismatch: {model}")
        proofs = {path.relative_to(REFERENCE).as_posix(): digest(path) for path in files}
        results[model] = dict(publisher=proofs)
        for version, library in (("base", args.base), ("candidate", args.candidate)):
            results[model][version] = check_model(
                scratch / f"{model}-{version}", model, library, manifest, groups, expected)
    return dict(core=args.core, inputs=digest(manifest), models=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=LAB / "decoder/base")
    parser.add_argument("--candidate", type=Path, default=LAB / "decoder/verify-final")
    parser.add_argument("--core", type=int, default=8)
    options = parser.parse_args()
    psutil.Process().cpu_affinity([options.core])
    os.environ.update(DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="1")
    with tempfile.TemporaryDirectory(dir=LAB) as directory:
        report = compare(options, Path(directory))
    target = HERE / "results/prompt-ids.json"
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8", newline="\n")
    if any(model[version]["mismatches"] for model in report["models"].values()
           for version in ("base", "candidate")):
        raise SystemExit("Prompt differences found. See results/prompt-ids.json.")
