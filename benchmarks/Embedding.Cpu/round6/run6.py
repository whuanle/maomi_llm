"""R6 builds on the R5 isolated builder and R4 exact-vector audit."""

import os
import sys
import shutil
import subprocess
from pathlib import Path

import psutil

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "round5"))
import lab  # noqa: E402
import summary  # noqa: E402


exp = lab.root / "artifacts/r6"
lab.here = here
lab.exp = lab.audit.exp = lab.replay.exp = summary.exp = exp
lab.versions = {
    "base": [],
    "stream": ["kernel", "stream"],
    "blocked": ["kernel", "stream", "blocked"],
    "longonly": ["kernel", "longonly"],
}


def probe(versions):
    for v in versions:
        name = lab.pkg.name + ".dll"
        shutil.copyfile(exp / v / name, exp / "probe" / name)
        subprocess.run(
            [
                "dotnet",
                exp / "probe/Maomi.LLM.JevEmbed.Tests.dll",
                exp / f"{v}-micro.csv",
            ],
            check=True,
        )


if __name__ == "__main__":
    os.environ["DOTNET_PROCESSOR_COUNT"] = "4"
    if sys.argv[1] != "build":
        os.environ["DOTNET_TieredCompilation"] = "0"
    psutil.Process().cpu_affinity([0, 2, 4, 6])
    action, *args = sys.argv[1:]
    if action == "build":
        for v in args:
            lab.build(v)
            if v != "base":
                source = exp / ("tree-" + v) / lab.pkg / "JevEmbedProjection.cs"
                marker = {
                    "stream": "JevPanel.Interleaved",
                    "blocked": "int groups =",
                    "longonly": "LongColumns",
                }[v]
                if marker not in source.read_text():
                    raise RuntimeError(f"Missing patch in {source}")
    elif action == "probe":
        probe(args)
    elif action == "bench":
        lab.bench("compare", 3, args)
    elif action == "repeat":
        lab.bench("repeat", 3, ["base", "longonly"])
    else:
        raise ValueError(action)
