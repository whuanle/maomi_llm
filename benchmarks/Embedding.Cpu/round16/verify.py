"""Offline round 16 replay. Requires Python 3.11+ and the preceding tracked reports."""
import csv
import json
import math
from zipfile import ZipFile
import compare
import sharing
from compare import HERE, r10, r14, schedule
from round12.verify import SUITES as OLD

SUITES = {**OLD, "kernels": ("packed", "kernels", 6), "models": ("packed", "models", 52),
          "batch-int8": ("packed", "batch-int8", 24), "batch-int8-gguf": ("packed", "batch-int8-gguf", 24),
          "reject": ("fma", "batch-int8", 2), "mapped": ("packed", "mapped", 32),
          "mapped-gguf": ("packed", "mapped-gguf", 34), "mapped-reject": ("fma", "mapped", 4)}


def regression():
    previous = HERE.parent / "round15"
    with ZipFile(HERE / "records.zip") as runs:
        dll = json.loads(runs.read(next(schedule())[-1] + ".json"))["sha256"][r14.DLL]
    with (HERE / "export.csv").open(encoding="utf-8-sig", newline="") as f:
        for model, row in zip(compare.CACHE, csv.DictReader(f), strict=True):
            if (row["model"] != model or row["library"] != dll
                    or (int(row["size"]), row["sha256"]) != compare.CACHE[model]
                    or not all(0 < float(row[k]) < math.inf for k in ("loadMs", "exportMs", "managedBytes"))):
                raise ValueError(row)
    with ZipFile(HERE / "regression.zip") as z, ZipFile(previous / "regression.zip") as old:
        files = {f"jev-{key}.json" for key in SUITES} | {
            "assemblies.json", "consumer-final.log", "int-final.log", "novnni.log", "web-real.log", "queries.json"}
        if sorted(z.namelist()) != sorted(files):
            raise ValueError("Unexpected regression archive entries")
        hashes = json.loads(z.read("assemblies.json"))
        old_dll = json.loads(old.read("assemblies.json"))["lib"]["11"]
        if z.testzip() or hashes["lib"]["11"] != dll or not r14.valid_digest(hashes["libPackage"]):
            raise ValueError("Package or benchmark assembly mismatch")
        sharing.verify(HERE, hashes["lib"])
        for key, expected in SUITES.items():
            x = json.loads(z.read(f"jev-{key}.json"))
            if ((x["RequestedMode"], x["Suite"], x["Passed"]) != expected or x["Failed"]
                    or len(x["Results"]) != expected[2] or not all(t["Passed"] for t in x["Results"])
                    or x["PackageHash"] != "dll:" + dll):
                raise ValueError(key)
        for name in ("consumer-final.log", "int-final.log", "novnni.log"):
            if z.read(name).splitlines() != old.read(name).splitlines():
                raise ValueError("Different package consumer output: " + name)
        web = z.read("web-real.log").decode().splitlines()
        for model in r10.REFERENCE:
            for flag in (True, False):
                if not any(x.startswith(f"PASS {model} packed={flag} ") for x in web):
                    raise ValueError(model)
        query = json.loads(z.read("queries.json"))
        if query["assembly"] != dll:
            raise ValueError("Query binary changed")
        baseline = json.loads((r14.HERE / "retrieval/quality.json").read_bytes())
        for model in r10.REFERENCE:
            if query[model] != baseline[model]["query"]["sha256"]["new"]:
                raise ValueError("MLQA query drift")
    extra = json.loads((HERE / "extra.json").read_bytes())
    old = json.loads((previous / "extra.json").read_bytes())
    if extra.pop("assembly") != dll or old.pop("assembly") != old_dll or extra != old:
        raise ValueError("Long documents or bilingual retrieval changed")
    print(f"PASS {sum(v[2] for v in SUITES.values())} JevEmbed checks, consumers, Web, retrieval and long inputs")


if __name__ == "__main__":
    compare.verify(HERE)
    regression()
