"""Run streaming document tests against the exact Runner assemblies."""
from hashlib import sha256
import json
import os
from statistics import median
import subprocess
from series import ROOT, DATA
from run import LAB, WEIGHTS, exclusive

DEST = ROOT / "documents-data"
VERSIONS = ["r3final", "r4final"]


def run():
    DEST.mkdir(exist_ok=True)
    binaries = {}
    for version in VERSIONS:
        source = LAB / version / "bin/Runner/release"
        build = LAB / version / "document-build"
        with exclusive():
            subprocess.run(["dotnet", "build", ROOT / "Documents", "-c", "Release", "--artifacts-path", build,
                            f"-p:RunnerDir={source}", "-p:NuGetAudit=false", "-v:q"], check=True)
        binary = build / "bin/Documents/release"
        for name in ("Maomi.LLM.Runtime.dll", "Maomi.LLM.Runtime.Translation.Marian.dll"):
            if sha256((source / name).read_bytes()).digest() != sha256((binary / name).read_bytes()).digest():
                raise ValueError((version, name))
        binaries[version] = binary / "Documents.dll"
    for cycle in range(3):
        for version in VERSIONS[::(-1 if cycle % 2 else 1)]:
            path = DEST / f"{version}.{cycle}.json"
            if path.exists():
                continue
            with exclusive():
                subprocess.run(["dotnet", binaries[version], WEIGHTS["marian-f32"], DATA, path.with_suffix(".tmp")],
                               check=True, env=dict(os.environ, DOTNET_TieredCompilation="0"))
                path.with_suffix(".tmp").replace(path)
            print(path.name, flush=True)


def verify(dest=DEST, versions=VERSIONS):
    documents = [json.loads(line) for line in (DATA / "long.en-zh.jsonl").read_bytes().splitlines()]
    expected = {}
    for version in versions:
        totals, first, display, gaps = [], [], [], []
        for cycle in range(3):
            data = json.loads((dest / f"{version}.{cycle}.json").read_bytes())
            if len(data) != len(documents):
                raise ValueError("Document count")
            totals.append(sum(doc["ms"] for doc in data))
            for doc, source in zip(data, documents):
                if doc["id"] != source["id"] or [r["id"] for r in doc["rows"]] != source["segments"]:
                    raise ValueError(doc["id"])
                for row in doc["rows"]:
                    result = row["result"]
                    if (not result["text"].strip() or result["reachedTokenLimit"] or
                            len(row["times"]) != result["generatedTokenCount"]):
                        raise ValueError(row["id"])
                    first.append(row["times"][0])
                    display.append(row["displayMs"])
                    gaps.extend(b - a for a, b in zip(row["times"], row["times"][1:]))
                content = (doc["output"], [r["result"] for r in doc["rows"]])
                if expected.setdefault(doc["id"], content) != content:
                    raise ValueError((version, cycle, doc["id"]))
        print(version, "total ms", totals, "first, gap, display ms", median(first), median(gaps), median(display))


if __name__ == "__main__":
    run()
    verify()
