"""Recompute the archived timings and check JevEmbed compatibility offline."""
import csv
import json
import subprocess
import sys
from statistics import median
from zipfile import ZipFile

import queries
from queries import HERE, r15

sys.path.insert(0, str(HERE.parent / "round17"))
from round17.verify import SUITES, sharing  # noqa: E402

r14 = r15.r14
previous = HERE.parent / "round19"


def long_documents():
    folder = HERE / "longdocs"
    subprocess.run([sys.executable, "-B", "-S", HERE.parent / "round12/longdocs.py",
                    "--verify", "--output", folder], check=True)
    ref = json.loads((previous / "extra.json").read_bytes())
    with (folder / "summary.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["tokens"] != "3921" or row["sha256"] != ref[row["model"]]["longNew"]:
                raise ValueError(row)


def regression(libraries):
    records = json.loads((HERE / "builds.json").read_bytes())
    timed, packaged = records["timed"], records["packaged"]
    if (timed["sha256"] != libraries["new"] or timed["normalized"] != packaged["normalized"]
            or not r14.valid_digest(timed["normalized"])):
        raise ValueError("Timing assembly or normalized image mismatch")
    for key, size in (("coffStamp", 4), ("mvid", 16), ("debugStamp", 4), ("codeViewGuid", 16), ("pdbChecksum", 32)):
        if (timed[key]["offset"] != packaged[key]["offset"]
                or any(len(bytes.fromhex(x[key]["hex"])) != size for x in (timed, packaged))):
            raise ValueError(key)
    dll = packaged["sha256"]
    with ZipFile(HERE / "regression.zip") as z, ZipFile(previous / "regression.zip") as old:
        files = {f"jev-{key}.json" for key in SUITES} | {
            "assemblies.json", "consumer-final.log", "int-final.log", "novnni.log", "web-real.log", "queries.json",
            "Runtime.log", "CoreOnly.log", "longdocs.json"}
        if sorted(z.namelist()) != sorted(files):
            raise ValueError("Unexpected regression archive entries")
        hashes = json.loads(z.read("assemblies.json"))
        old_dll = json.loads(old.read("assemblies.json"))["lib"]["11"]
        if libraries["base"] != old_dll or z.testzip() or hashes["lib"]["11"] != dll or not r14.valid_digest(hashes["libPackage"]):
            raise ValueError("Package or benchmark assembly mismatch")
        if json.loads(z.read("longdocs.json")) != libraries:
            raise ValueError("Long document assembly mismatch")
        if not r14.valid_digest(hashes["corePackage"]):
            raise ValueError("Invalid core package hash")
        for suite, size in (("Runtime", 343), ("CoreOnly", 208)):
            if z.read(suite + ".log").decode().splitlines()[-1] != f"Tests: {size}, passed: {size}, failed: 0":
                raise ValueError(suite)
        print("PASS 343 Runtime and 208 CoreOnly checks")
        sharing.verify(HERE, hashes["lib"])
        for key, expected in SUITES.items():
            x = json.loads(z.read(f"jev-{key}.json"))
            if ((x["RequestedMode"], x["Suite"], x["Passed"]) != expected or x["Failed"]
                    or len(x["Results"]) != expected[2] or not all(t["Passed"] for t in x["Results"])
                    or x["CoreHash"] != "dll:" + hashes["core"]["11"] or x["PackageHash"] != "dll:" + dll):
                raise ValueError(key)
        for name in ("consumer-final.log", "int-final.log", "novnni.log"):
            if z.read(name).splitlines() != old.read(name).splitlines():
                raise ValueError("Different package consumer output: " + name)
        web = z.read("web-real.log").decode().splitlines()
        for model in r15.r10.REFERENCE:
            for flag in (True, False):
                if not any(x.startswith(f"PASS {model} packed={flag} ") for x in web):
                    raise ValueError(model)
        query = json.loads(z.read("queries.json"))
        if query["assembly"] != dll:
            raise ValueError("Query binary changed")
        baseline = json.loads((r14.HERE / "retrieval/quality.json").read_bytes())
        for model in r15.r10.REFERENCE:
            if query[model] != baseline[model]["query"]["sha256"]["new"]:
                raise ValueError("MLQA query drift")
    extra = json.loads((HERE / "extra.json").read_bytes())
    old = json.loads((previous / "extra.json").read_bytes())
    if extra.pop("assembly") != dll or old.pop("assembly") != old_dll or extra != old:
        raise ValueError("Long documents or bilingual retrieval changed")
    print(f"PASS {sum(v[2] for v in SUITES.values())} JevEmbed checks, consumers, Web, retrieval and long inputs")


def attention(collect=False):
    raw = r15.r10.rows((HERE / "attention.csv").read_bytes())
    shapes = [(d, n, q) for d in (64, 128) for n in range(4, 12)
              for q in ((n, 1) if d == 128 else (n,))]
    expected = ((shape, pair, tag) for shape in shapes for pair in range(6)
                for tag in ("base", "new")[::(-1 if pair % 2 else 1)])
    digests, timings = {}, {}
    for x, (shape, pair, tag) in zip(raw, expected, strict=True):
        digest = x["sha256"]
        if (tuple(int(x[k]) for k in ("width", "keys", "queries")) != shape or x["tag"] != tag
                or int(x["pair"]) != pair or not 0 < float(x["us"]) < 100000
                or not r14.valid_digest(digest) or digests.setdefault(shape, digest) != digest):
            raise ValueError(x)
        timings.setdefault((shape, tag), []).append(float(x["us"]))
    summary = []
    for shape in shapes:
        a, b = (median(timings[shape, tag]) for tag in ("base", "new"))
        summary.append(dict(width=shape[0], keys=shape[1], queries=shape[2], baseUs=round(a, 3),
                            newUs=round(b, 3), timePct=round(100 * (b / a - 1), 2)))
    path = HERE / "attention-summary.csv"
    if collect:
        path.write_bytes(r14.csv_bytes(summary))
    if path.read_bytes().replace(b"\r\n", b"\n") != r14.csv_bytes(summary):
        raise ValueError("Attention table changed")
    print("PASS 24 short attention shapes, 288 timed groups")


if __name__ == "__main__":
    for folder in (HERE, HERE / "after"):
        subprocess.run([sys.executable, "-B", "-S", HERE / "short_profile.py", "--output", folder], check=True)
    attention()
    long_documents()
    r15.verify(HERE)
    queries.verify(HERE)
    with ZipFile(HERE / "records.zip") as archive:
        builds = {tag: json.loads(archive.read(name + ".json"))["sha256"][r14.DLL]
                  for *_, tag, name in r14.schedule()}
    regression(builds)
