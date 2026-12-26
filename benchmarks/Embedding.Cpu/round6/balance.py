"""Offline admission-order experiment, independent of the main FIFO comparison."""

import csv
import os
import shutil
import subprocess
import time

import psutil
from run6 import lab, exp, here


def build():
    source = exp / "balance-src"
    source.mkdir(exist_ok=True)
    shutil.copy2(here.parent / "Program.cs", source)
    subprocess.run(
        ["git", "apply", "--ignore-space-change", here / "balance.patch"],
        cwd=source,
        check=True,
    )
    assert 'args.Contains("longest")' in (source / "Program.cs").read_text()
    subprocess.run(
        [
            "dotnet",
            "build",
            here / "Balance.csproj",
            "-c",
            "Release",
            "-p:NuGetAudit=false",
            "-p:UseSharedCompilation=false",
            "--artifacts-path",
            exp / "obj-balance",
            "-o",
            exp / "fifo",
        ],
        check=True,
    )
    shutil.copytree(exp / "fifo", exp / "longest", dirs_exist_ok=True)
    name = lab.pkg.name + ".dll"
    for v in ("fifo", "longest"):
        assert lab.audit.digest(exp / v / name) == lab.audit.digest(
            exp / "blocked" / name
        )


def replay():
    run = lab.run
    run.lab = exp
    run.out = exp / "balance"
    run.out.mkdir(exist_ok=False)
    for r in range(2):
        for i, model in enumerate(run.models[10:]):
            for v in ("fifo", "longest")[:: (-1) ** (i + r)]:
                psutil.cpu_percent(percpu=True)
                flags = ["packed", v]
                run.execute(
                    model, "doc", v, 4, 8, r, mask="55", flags=flags, tag="-balance"
                )
                cpu = psutil.cpu_percent(percpu=True)
                with (run.out / "system.csv").open("a", newline="") as out:
                    csv.writer(out).writerow(
                        [
                            time.strftime("%Y-%m-%dT%H:%M:%S"),
                            "55",
                            v,
                            model,
                            "doc",
                            r,
                            *cpu,
                        ]
                    )


if __name__ == "__main__":
    psutil.Process().cpu_affinity([0, 2, 4, 6])
    os.environ["DOTNET_PROCESSOR_COUNT"] = "4"
    build()
    replay()
