"""Replay the built .NET 11 package at batch size four. Ignore the timings."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
DLL = "Maomi.LLM.Runtime.Embedding.JevEmbed.dll"


def collect(package):
    import measure

    dest = measure.OUT / "package-driver"
    copytree(measure.DLL.parent, dest)
    with ZipFile(package) as z:
        assembly = z.read("lib/net11.0/" + DLL)
    (dest / DLL).write_bytes(assembly)
    measure.DLL = dest / measure.DLL.name
    measure.run_series("package", ["doc", "query"], [4], 1)
    checks = dict(package=sha256(package.read_bytes()).hexdigest(), assembly=sha256(assembly).hexdigest(), outputs=[])
    for model in measure.MODELS:
        for mode, n in (("doc", 32), ("query", 100)):
            blob = (measure.OUT / "package" / f"{model}-{mode}-b4-r0.bin").read_bytes()
            checks["outputs"].append(dict(model=model, mode=mode, count=n, sha256=sha256(blob).hexdigest()))
    return checks


def verify(checks):
    with ZipFile(HERE.parent / "round9/records.zip") as z:
        rows = list(csv.DictReader(z.read("compare/quality-rounds.csv").decode().splitlines()))
    expected = [dict(model=m, mode=x["mode"], count=int(x["requests"]), sha256=x[column])
                for m, column in (("jevembed-kalm-mini", "refSha256"), ("jevembed-qwen3-0.6b", "sha256"))
                for x in rows if x["model"] == m and x["round"] == "0"]
    if checks["outputs"] != expected or sum(x["count"] for x in expected) != 264:
        raise ValueError("Unexpected final package output")
    print("PASS 264 package vectors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path)
    args = parser.parse_args()
    if args.package:
        checks = collect(args.package)
        verify(checks)
        (HERE.parents[2] / "artifacts/r10/selected.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf8")
    else:
        verify(json.loads((HERE / "selected.json").read_bytes()))
