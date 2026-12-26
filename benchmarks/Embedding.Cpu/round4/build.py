import shutil
import subprocess
import os
import sys
import psutil
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[2]
exp = root / "artifacts/r4"
pkg = Path("src/Maomi.LLM.Runtime.Embedding.JevEmbed")


def build(name):
    if name not in ("base", "align", "tile", "reuse"):
        raise ValueError(name)
    tree = exp / ("tree-" + name)
    tree.mkdir(exist_ok=True, parents=True)
    for f in (
        "global.json",
        "Directory.Build.props",
        "Directory.Build.targets",
        "README.md",
    ):
        shutil.copyfile(root / f, tree / f)
    for d in (
        "Maomi.LLM.Runtime",
        "ModelKernels",
        "Maomi.LLM.Runtime.Embedding",
        "Maomi.LLM.Runtime.Embedding.Shared",
        "Maomi.LLM.Runtime.Embedding.JevEmbed",
    ):
        shutil.copytree(
            root / "src" / d,
            tree / "src" / d,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("bin", "obj"),
        )
    if name != "base":
        subprocess.run(
            ["git", "apply", "--ignore-space-change", here / (name + ".patch")],
            cwd=tree,
            check=True,
        )
    opts = [
        "-c",
        "Release",
        "-m:2",
        "-p:UseSharedCompilation=false",
        "-p:NuGetAudit=false",
        "--artifacts-path",
        exp / ("build-" + name),
        "-o",
        exp / name,
    ]
    if name == "base":
        subprocess.run(
            ["dotnet", "build", here.parent, "-p:Candidate=true", *opts], check=True
        )
    else:
        shutil.copytree(exp / "base", exp / name, dirs_exist_ok=True)
        subprocess.run(
            ["dotnet", "build", tree / pkg, "-f", "net11.0", *opts], check=True
        )
        for file in (exp / "base").glob("*"):
            if not file.name.startswith(pkg.name + "."):
                shutil.copy2(file, exp / name / file.name)


if __name__ == "__main__":
    os.environ["DOTNET_PROCESSOR_COUNT"] = "2"
    psutil.Process().cpu_affinity([8, 9])
    for v in sys.argv[1:]:
        build(v)
