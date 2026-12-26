"""Compare the checked-in JevEmbed implementation with a 16-column down projection."""

import os
import json
import zipfile
import sys
import subprocess
import shutil
from pathlib import Path
import psutil

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "round5"))
import lab  # noqa: E402
import summary  # noqa: E402

exp = lab.root / "artifacts/r7"
lab.here = here
lab.exp = lab.audit.exp = lab.replay.exp = summary.exp = exp
lab.versions = {"base": [], "down": ["down"]}


def select_inputs():
    # Rebuild the fixed subset from local MLQA when the full lab is not available.
    manifest = json.loads((here.parent / "results/corpus.json").read_bytes())
    files = ["doc-en.json", "query-en.json", "warm-en.json"]
    folder = lab.run.lab
    if not all((folder / name).exists() for name in files):
        source = folder / "MLQA_V1.zip"
        if (
            lab.run.digest(source)
            != "246e8089933d13007fe80684d5c5c0713d6834cf8b3b4a0ec7c66f0a0d2baac8"
        ):
            raise ValueError("Unexpected MLQA archive")
        with zipfile.ZipFile(here / "records.zip") as z:
            keys = json.loads(z.read("keys.json"))
        with zipfile.ZipFile(source) as z:
            pages = json.loads(z.read("MLQA_V1/dev/dev-context-en-question-en.json"))[
                "data"
            ]
        rows = {}
        for page in pages:
            for paragraph in page["paragraphs"]:
                text = paragraph["context"]
                rows[lab.run.key(text)] = dict(text=text, role="d", lang="en")
                for qa in paragraph["qas"]:
                    text = qa["question"]
                    rows[lab.run.key(text)] = dict(text=text, role="q", lang="en")
        folder = exp / "inputs"
        folder.mkdir(parents=True, exist_ok=True)
        for name in files:
            lab.run.save(folder / name, {k: rows[k] for k in keys[name.split("-")[0]]})
    for name in files:
        if lab.run.digest(folder / name) != manifest[name]["sha256"]:
            raise ValueError(f"Changed input file: {name}")
    lab.run.lab = folder


def probe(v):
    name = lab.pkg.name + ".dll"
    shutil.copyfile(exp / v / name, exp / "probe" / name)
    subprocess.run(
        ["dotnet", exp / "probe/Maomi.LLM.JevEmbed.Tests.dll", exp / f"{v}-micro.csv"],
        check=True,
    )


if __name__ == "__main__":
    os.environ["DOTNET_PROCESSOR_COUNT"] = "4"
    psutil.Process().cpu_affinity([0, 2, 4, 6])
    action, *args = sys.argv[1:]
    if action == "build":
        for v in args:
            lab.build(v)
            if v != "base":
                source = exp / ("tree-" + v) / lab.pkg / "JevEmbedProjection.cs"
                if "JevPanel.Down16" not in source.read_text():
                    raise RuntimeError(f"Missing patch in {source}")
    elif action == "probe":
        os.environ["DOTNET_TieredCompilation"] = "0"
        for v in args:
            probe(v)
    elif action == "check":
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
                exp / "obj-check",
                "-o",
                test,
            ],
            check=True,
        )
        name = lab.pkg.name + ".dll"
        if lab.audit.digest(test / name) != lab.audit.digest(exp / "down" / name):
            raise RuntimeError("Different test assembly")
        os.environ["DOTNET_TieredCompilation"] = "0"
        data = subprocess.check_output(
            ["dotnet", test / "Maomi.LLM.JevEmbed.Tests.dll"]
        )
        print(data.decode())
        (exp / "cancellation.txt").write_bytes(data)
    elif action == "bench":
        select_inputs()
        lab.bench("compare", 3, ["base", "down"])
    else:
        raise ValueError(action)
