"""Offline round 15 replay. Requires Python 3.11+ and the preceding tracked reports."""
import json
from zipfile import ZipFile
import compare
import first
import micro
from compare import HERE, r10, r14
from round12.verify import SUITES as OLD

SUITES = {**OLD, "kernels": ("packed", "kernels", 6), "models": ("packed", "models", 52),
          "batch-int8": ("packed", "batch-int8", 24), "batch-int8-gguf": ("packed", "batch-int8-gguf", 24),
          "reject": ("fma", "batch-int8", 2)}


def regression():
    apps = first.builds(HERE)
    dll = apps["new"][r14.DLL]
    with ZipFile(HERE / "regression.zip") as z, ZipFile(r14.HERE / "regression.zip") as old:
        hashes = json.loads(z.read("assemblies.json"))
        if (z.testzip() or hashes["lib"]["11"] != dll or
                json.loads(old.read("assemblies.json"))["lib"]["11"] != apps["base"][r14.DLL]):
            raise ValueError("Package or benchmark assembly mismatch")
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
    old = json.loads((r14.HERE / "extra.json").read_bytes())
    if extra.pop("assembly") != dll or old.pop("assembly") != apps["base"][r14.DLL] or extra != old:
        raise ValueError("Long documents or bilingual retrieval changed")
    print(f"PASS {sum(v[2] for v in SUITES.values())} JevEmbed checks, consumers, Web, retrieval and long inputs")


if __name__ == "__main__":
    compare.verify(HERE)
    first.verify(HERE)
    micro.verify(HERE)
    regression()
