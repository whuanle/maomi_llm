"""Offline startup, tokenizer and integration checks using the archived results."""
import json
import sys
from zipfile import ZipFile

from measure import CORE, HERE, previous, r14, summarize

# Reuse the previous rounds' JevEmbed compatibility checks.
sys.path.insert(0, str(previous.HERE))
from round17.verify import SUITES, sharing  # noqa: E402


def check_core(z, hashes, libraries):
    if hashes["core"]["11"] != libraries[CORE] or not r14.valid_digest(hashes["corePackage"]):
        raise ValueError("Core package drift")
    package_log = z.read("verify-final.log").decode().splitlines()
    if package_log != [f"PASS {v} rewind and changed tail rejected" for v in range(8, 12)]:
        raise ValueError("Changed package consumer output")
    for suite, size in (("Runtime", 343), ("CoreOnly", 208)):
        if z.read(suite + ".log").decode().splitlines()[-1] != f"Tests: {size}, passed: {size}, failed: 0":
            raise ValueError(suite)
    cases = z.read("CoreOnly.log").decode().splitlines()[:-1]
    if len(cases) != 7 or sum("/integrity-" in x for x in cases) != 4:
        raise ValueError(cases)
    for run in range(1, 9):
        if z.read(f"stress-{run}.log").decode().splitlines() != cases + ["Tests: 7, passed: 7, failed: 0"]:
            raise ValueError(run)
    print("PASS Runtime, CoreOnly, repeated integrity checks and .NET 8-11 package checks")


def regression(libraries):
    dll = libraries[r14.DLL]
    with ZipFile(HERE / "regression.zip") as z, ZipFile(previous.HERE / "regression.zip") as old:
        files = {f"jev-{key}.json" for key in SUITES} | {
            "assemblies.json", "consumer-final.log", "int-final.log", "novnni.log", "web-real.log", "queries.json"}
        files.update({"Runtime.log", "CoreOnly.log", "verify-final.log"})
        files.update(f"stress-{i}.log" for i in range(1, 9))
        if sorted(z.namelist()) != sorted(files):
            raise ValueError("Unexpected regression archive entries")
        hashes = json.loads(z.read("assemblies.json"))
        old_dll = json.loads(old.read("assemblies.json"))["lib"]["11"]
        check_core(z, hashes, libraries)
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
        for model in previous.MODELS:
            for flag in (True, False):
                if not any(x.startswith(f"PASS {model} packed={flag} ") for x in web):
                    raise ValueError(model)
        query = json.loads(z.read("queries.json"))
        if query["assembly"] != dll:
            raise ValueError("Query binary changed")
        baseline = json.loads((r14.HERE / "retrieval/quality.json").read_bytes())
        for model in previous.MODELS:
            if query[model] != baseline[model]["query"]["sha256"]["new"]:
                raise ValueError("MLQA query drift")
    extra = json.loads((HERE / "extra.json").read_bytes())
    old = json.loads((previous.HERE / "extra.json").read_bytes())
    if extra.pop("assembly") != dll or old.pop("assembly") != old_dll or extra != old:
        raise ValueError("Long documents or bilingual retrieval changed")
    print(f"PASS {sum(v[2] for v in SUITES.values())} JevEmbed checks, consumers, Web, retrieval and long inputs")


if __name__ == "__main__":
    regression(summarize(HERE))
