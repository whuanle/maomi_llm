"""Run cancellation, exact boundary and frozen model checks against the measured DLL."""

import os
import subprocess
from pathlib import Path
import psutil
from run6 import lab, exp, here


def regression():
    psutil.Process().cpu_affinity([0, 2, 4, 6])
    os.environ["DOTNET_PROCESSOR_COUNT"] = "4"
    test = exp / "test"
    subprocess.run(
        [
            "dotnet",
            "build",
            here / "Check.csproj",
            "-c",
            "Release",
            "-p:NuGetAudit=false",
            "-p:UseSharedCompilation=false",
            "--artifacts-path",
            exp / "obj-test",
            "-o",
            test,
        ],
        check=True,
    )
    name = lab.pkg.name + ".dll"
    assert lab.audit.digest(test / name) == lab.audit.digest(exp / "blocked" / name)
    os.environ["DOTNET_TieredCompilation"] = "0"
    cmd = ["dotnet", test / "Maomi.LLM.JevEmbed.Tests.dll"]
    data = subprocess.check_output(cmd)
    print(data.decode())
    (exp / "cancellation.txt").write_bytes(data)
    models = Path(os.getenv("JEV_MODELS", "G:/models/maomi-bench"))
    for suite in ("smoke", "documents", "long"):
        subprocess.run(
            [
                *cmd,
                "--suite",
                suite,
                "--mode",
                "packed",
                "--model-root",
                models,
                "--data",
                lab.run.lab,
                "--json",
                exp / f"{suite}.json",
                *(["--case", "boundary1024"] if suite == "long" else []),
            ],
            check=True,
        )


if __name__ == "__main__":
    regression()
