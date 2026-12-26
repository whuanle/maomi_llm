"""Summarize the raw process and request timings. With no arguments verify the archive."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
from statistics import median
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
MODELS = ("jevembed-kalm-mini", "jevembed-qwen3-0.6b")
RUNS = {
    "compare": (3, ["base", "full", "r3"]),
    "split": (1, ["base", "gqa", "wide", "gate"]),
    "default": (1, ["base", "full"]),
}


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def encode(data):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=data[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return stream.getvalue().encode()


def timings(z):
    rounds, summary = [], []
    for tag, (count, versions) in RUNS.items():
        for model in MODELS:
            for mode, n, tokens in (("doc", 32, 7654), ("query", 100, 1270)):
                orders = {}
                for version in versions:
                    group = []
                    for r in range(count):
                        prefix = f"{tag}/{version}-{model}-{mode}-w4c8-r{r}-{tag}"
                        tm, = rows(z.read(prefix + ".time"))
                        req = rows(z.read(prefix + ".csv"))
                        order = [(x["key"], int(x["tokens"])) for x in req]
                        if (len(req) != n or len(set(x[0] for x in order)) != n
                                or sum(x[1] for x in order) != tokens
                                or any(x["truncated"] != "False" for x in req)
                                or orders.setdefault(r, order) != order):
                            raise ValueError(f"Unexpected inputs: {prefix}")
                        subs = [float(x["submit"]) for x in req]
                        ends = [float(x["end"]) for x in req]
                        if (subs != [0] * 8 + sorted(ends)[:-8] or
                                not all(a <= float(x["start"]) <= b <= float(tm["ms"]) + .001
                                        for a, x, b in zip(subs, req, ends))):
                            raise ValueError(f"Invalid timing: {prefix}")
                        latency = sorted(b - a for a, b in zip(subs, ends))
                        group.append(dict(tag=tag, model=model, mode=mode, version=version, run=r,
                                          seconds=float(tm["ms"]) / 1000, p95ms=latency[math.ceil(.95*n)-1],
                                          cpuSeconds=float(tm["cpu"]) / 1000, peakMiB=float(tm["peak"]),
                                          controlledBytes=int(tm["high"]), allocatedBytes=int(tm["allocated"])))
                    rounds.extend(group)
                    seconds = median(x["seconds"] for x in group)
                    p95 = median(x["p95ms"] for x in group)
                    if version == "base":
                        base, tail = seconds, p95
                    summary.append(dict(tag=tag, model=model, mode=mode, version=version, runs=count,
                                        seconds=round(seconds, 4), timePct=round(100*(seconds/base-1), 2),
                                        tokensPerSec=round(tokens/seconds, 2), p95ms=round(p95, 3),
                                        p95Pct=round(100*(p95/tail-1), 2),
                                        cpuSeconds=round(median(x["cpuSeconds"] for x in group), 3),
                                        peakMiB=round(max(x["peakMiB"] for x in group), 2)))
    return {"rounds.csv": encode(rounds), "summary.csv": encode(summary)}


def collect(folder, output, history):
    from types import SimpleNamespace
    import quality

    output.mkdir(exist_ok=False)
    with ZipFile(output / "records.zip", "w", compression=ZIP_DEFLATED) as z:
        for tag, (count, versions) in RUNS.items():
            results = folder / ("audit-" + tag)
            quality.analyze(SimpleNamespace(history=history, measurements=folder/tag,
                                             versions=versions, rounds=count, output=results))
            for path in sorted((folder / tag).glob("*.*")):
                z.write(path, f"{tag}/{path.name}")
            for path in sorted(results.glob("quality-*.csv")):
                z.write(path, f"{tag}/{path.name}")
        for v in sorted({v for _, versions in RUNS.values() for v in versions}):
            z.write(folder / (v + ".json"), f"build/{v}.json")


def verify_extras(z, folder):
    tokens = rows((folder / "tokenizer.csv").read_bytes())
    versions = RUNS["compare"][1]
    pairs = {(m, v) for m in MODELS for v in versions}
    if len(tokens) != len(pairs) or {(x["model"], x["version"]) for x in tokens} != pairs:
        raise ValueError("Missing tokenizer checks")
    for x in tokens:
        build = json.loads(z.read(f"build/{x['version']}.json"))
        if (x["dll"] != build["binary"] or x["inputs"] != "132" or x["ids"] != "8924"
                or any((x["tokens"], x["tokenizer"]) != (y["tokens"], y["tokenizer"])
                       for y in tokens if y["model"] == x["model"])):
            raise ValueError("Tokenizer or assembly drift")
    runs = json.loads((folder / "web.json").read_bytes())
    if [run["packed"] for run in runs] != [False, True]:
        raise ValueError("Missing Web mode")
    for run in runs:
        tag, version = ("compare", "full") if run["packed"] else ("default", "base")
        cap = run["capacity"]
        if cap["rejected"] or cap["expired"] or cap["submittedVectors"] != 16 or not 0 < cap["peakCompute"] <= 4:
            raise ValueError("Unexpected Web capacity")
        vectors = {(x["model"], x["key"]): x for x in rows(z.read(f"{tag}/quality-vectors.csv"))
                   if x["round"] == "0" and x["version"] == "full" and x["reference"] == "base"}
        expected = []
        for model in MODELS:
            for mode in ("doc", "query"):
                path = f"{tag}/{version}-{model}-{mode}-w4c8-r0-{tag}.csv"
                for row in rows(z.read(path))[:4]:
                    value = vectors[model, row["key"]]
                    expected.append(dict(model=model, key=row["key"], tokens=int(row["tokens"]),
                                         sha256=value["sha256" if run["packed"] else "refSha256"]))
        if expected != run["results"]:
            raise ValueError(f"Web output drift: {tag}")
    print("PASS tokenizer and HTTP records")


def verify(folder, write):
    with ZipFile(folder / "records.zip") as z:
        if z.testzip() is not None:
            raise ValueError("Corrupt archive")
        if folder == HERE and not write:
            verify_extras(z, folder)
        for name, data in timings(z).items():
            path = folder / name
            if write:
                path.write_bytes(data)
            elif path.read_bytes() != data:
                raise ValueError(f"Summary drift: {name}")
        for tag, (count, versions) in RUNS.items():
            q = rows(z.read(f"{tag}/quality-rounds.csv"))
            ranks = rows(z.read(f"{tag}/quality-rank.csv"))
            if tag == "compare":
                for model in MODELS:
                    for mode in ("doc", "query"):
                        for r in range(count):
                            pair = {x["version"]: x["sha256"] for x in q
                                    if x["model"] == model and x["mode"] == mode and int(x["round"]) == r
                                    and x["reference"] == "base"}
                            if "r3" in versions and pair["full"] != pair["r3"]:
                                raise ValueError(f"R3 digest mismatch for {model}/{mode}/{r}")
                archived = sum(x["reference"] == "R3" for x in q)
                if archived not in (0, len(versions) * count * 4):
                    raise ValueError("Incomplete historical comparison")
                print("Historical R3 comparison:", "included" if archived else "not supplied")
            for v in versions[1:]:
                selected = [x for x in q if x["version"] == v and x["reference"] == "base"]
                checks = [x for x in ranks if x["version"] == v and x["reference"] == "base"]
                if (len(selected) != 4 * count or len(checks) != 10 * count or
                        any(float(x["minCos"]) < .99999 or float(x["maxAbs"]) > 1e-4
                            or float(x["maxNormErr"]) >= 1e-5 for x in selected) or
                        any(int(x["exact10"]) != 100 for x in checks)):
                    raise ValueError(f"Quality drift: {tag}/{v}")
            for x in q:
                if ((tag == "default" and x["reference"] == "base") or
                        (tag == "compare" and x["reference"] == "R3" and x["version"] in ("full", "r3"))):
                    if x["exactVectors"] != x["requests"]:
                        raise ValueError(f"Unexpected vector drift: {x}")
    print("PASS timings, summary tables and archived quality checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", type=Path, help="Fresh measurement root containing the three series")
    parser.add_argument("--history", type=Path, help="Optional R3 new-* files for strict historical comparison")
    parser.add_argument("--without-r3", action="store_true", help="Compare only the two committed implementations")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.without_r3:
        RUNS["compare"] = (3, ["base", "full"])
    if args.collect:
        if not args.output:
            parser.error("--collect requires a new --output directory")
        collect(args.collect, args.output, args.history)
    verify(args.output or HERE, bool(args.collect))
