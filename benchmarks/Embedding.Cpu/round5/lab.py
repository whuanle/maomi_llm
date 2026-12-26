from pathlib import Path
import os
import sys
import shutil
import subprocess
import time
import csv
import psutil

here = Path(__file__).resolve().parent
root = here.parents[2]
exp = root / "artifacts/r5"
r4 = here.parent / "round4"
sys.path.insert(0, str(r4))
import audit  # noqa: E402
import replay  # noqa:E402
from replay import run  # noqa:E402

pkg = Path("src/Maomi.LLM.Runtime.Embedding.JevEmbed")
versions = {"base": [], "math": ["math"], "both": ["math", "first"], "first": ["first"]}


def build(v):
    if v not in versions:
        raise ValueError(v)
    dst = exp / v
    tree = exp / ("tree-" + v)
    opts = [
        "-m:2",
        "-p:NuGetAudit=false",
        "-p:UseSharedCompilation=false",
        "-c",
        "Release",
        "--artifacts-path",
        exp / ("obj-" + v),
        "-o",
        dst,
    ]
    if v == "base":
        subprocess.run(
            ["dotnet", "build", here.parent, "-p:Candidate=true", *opts], check=True
        )
        subprocess.run(
            [
                "dotnet",
                "build",
                r4 / "Probe.csproj",
                f"-p:Base={dst}",
                *opts[:-3],
                exp / "obj-probe",
                "-o",
                exp / "probe",
            ],
            check=True,
        )
        return
    tree.mkdir(exist_ok=True, parents=True)
    for f in [
        "global.json",
        "README.md",
        "Directory.Build.props",
        "Directory.Build.targets",
    ]:
        shutil.copy2(root / f, tree / f)
    for name in [
        "ModelKernels",
        "Maomi.LLM.Runtime",
        "Maomi.LLM.Runtime.Embedding",
        "Maomi.LLM.Runtime.Embedding.Shared",
        pkg.name,
    ]:
        shutil.copytree(
            root / "src" / name,
            tree / "src" / name,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("obj", "bin"),
        )
    for patch in versions[v]:
        subprocess.run(
            ["git", "apply", "--ignore-space-change", here / (patch + ".patch")],
            check=True,
            cwd=tree,
        )
    subprocess.run(["dotnet", "build", tree / pkg, "-f", "net11.0", *opts], check=True)
    for f in (exp / "base").iterdir():
        if f.is_file() and not f.name.startswith(pkg.name + "."):
            shutil.copy2(f, dst / f.name)


def bench(tag, nrounds, vlist, short=False):
    if not tag.isalnum() or set(vlist) - set(versions):
        raise ValueError(tag)
    run.out = exp / tag
    run.out.mkdir(exist_ok=False)
    for f in ["query-en.json", "doc-en.json", "warm-en.json"]:
        shutil.copyfile(run.lab / f, exp / f)
    run.lab = exp
    for r in range(nrounds):
        for i, m in enumerate(run.models[10:]):
            for j, mode in enumerate(("doc", "query")):
                n = (8 if mode == "doc" else 32) if short else 0
                # Rotate each version through all positions across three rounds.
                shift = (i + j + r) % len(vlist)
                for v in vlist[shift:] + vlist[:shift]:
                    psutil.cpu_percent(percpu=True)
                    run.execute(
                        m,
                        mode,
                        v,
                        4,
                        8,
                        r,
                        n=n,
                        mask="55",
                        flags=["packed"],
                        tag="-" + tag,
                    )
                    cpu = psutil.cpu_percent(percpu=True)
                    with (run.out / "system.csv").open("a", newline="") as out:
                        csv.writer(out).writerow(
                            [
                                time.strftime("%Y-%m-%dT%H:%M:%S"),
                                "55",
                                v,
                                m,
                                mode,
                                r,
                                *cpu,
                            ]
                        )


if __name__ == "__main__":
    os.environ["DOTNET_PROCESSOR_COUNT"] = "4"
    psutil.Process().cpu_affinity([0, 2, 4, 6])
    if sys.argv[1] == "build":
        for v in sys.argv[2:]:
            build(v)
    elif sys.argv[1] in ("short", "full"):
        bench(sys.argv[2], int(sys.argv[3]), sys.argv[4:], sys.argv[1] == "short")
    elif sys.argv[1] == "audit":
        audit.exp = replay.exp = exp
        audit.audit(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    else:
        raise ValueError(sys.argv[1])
