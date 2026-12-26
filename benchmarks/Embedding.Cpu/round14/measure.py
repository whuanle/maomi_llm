"""Run the paired JevEmbed experiment and verify its timing and vector reports offline."""
import argparse
from base64 import b64decode, b64encode
import csv
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
from statistics import median
import struct
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from round11 import results  # noqa: E402

r10 = results.r10
ROOT = HERE.parents[2]
WORK = ROOT / "artifacts/r14"
OUT = WORK / "measure"
DLL = "Maomi.LLM.Runtime.Embedding.JevEmbed.dll"
ENV = dict(DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="4")


def schedule(retrieval=False):
    for r in ([0] if retrieval else results.RUNS):
        for m, model in enumerate(r10.REFERENCE):
            for i, mode in enumerate(("retrieval",) if retrieval else ("doc", "query")):
                for v in results.VERSIONS[::(-1 if (r + m + i) % 2 else 1)]:
                    name = f"{v}/{model}-retrieval" if retrieval else r10.prefix(v, model, mode, 1, r)
                    yield model, mode, r, v, name


def input_keys(src):
    pairs = [line.split("\t") for line in src.read_text(encoding="ascii").splitlines()]
    if [k for k, _ in pairs[:2]] != ["warm", "warm"]:
        raise ValueError(f"{src}: missing warmups")
    for k, text in pairs[2:]:
        if sha256(b"1226:" + b64decode(text, validate=True)).hexdigest() != k:
            raise ValueError(f"{src}: text key mismatch")
    return [k for k, _ in pairs[2:]]


def app_hashes(driver):
    if json.loads(driver.with_suffix(".runtimeconfig.json").read_bytes())["runtimeOptions"]["tfm"] != "net11.0":
        raise ValueError(driver)
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in (driver, driver.parent / DLL)}


def launch_metadata(hashes, version):
    env = dict(**ENV, MAOMI_BENCH_JEV_INT8=str(int(version == "new")))
    return dict(sha256=hashes, env=env, mask="55", workers=4, batch=1)


def prepare(source):
    from round7 import run7
    run7.select_inputs()
    lab = run7.lab.run
    source.mkdir(parents=True, exist_ok=True)
    ref = r10.reference()
    for model, mode, r, v, _ in schedule():
        if v != "base":
            continue
        warm = [("warm", text) for _, text in lab.read(model, "warm")[:2]]
        data = warm + lab.read(model, mode, r)
        path = source / f"{model}-{mode}-{r}.tsv"
        path.write_text("".join(k + "\t" + b64encode(t.encode()).decode() + "\n" for k, t in data),
                        encoding="ascii", newline="")
        if input_keys(path) != [x["key"] for x in ref[model, mode, r]]:
            raise ValueError(path)


def run(args):
    hashes = app_hashes(args.driver)
    out = args.work
    for path in out.glob("*/jevembed-*.json"):
        if json.loads(path.read_bytes()) != launch_metadata(hashes, path.parent.name):
            raise ValueError(f"{path}: retrieval and timing runs must use the same build")
    ref = r10.reference()
    jobs = []
    if args.retrieval:
        labels = (args.queries / "labels.json").read_bytes()
        queries = list(json.loads(labels)["gold"])
        if len(queries) != 39:
            raise ValueError("Expected 39 retrieval queries")
    for model, mode, r, v, name in schedule(args.retrieval):
        src = (args.queries / f"{model}-retrieval.tsv" if args.retrieval else
               args.source / f"{model}-{mode}-{r}.tsv")
        keys = queries if args.retrieval else [x["key"] for x in ref[model, mode, r]]
        if input_keys(src) != keys:
            raise ValueError(f"{src}: unexpected keys or order")
        weight = args.models / model / "model.safetensors"
        if not weight.is_file():
            raise FileNotFoundError(weight)
        if any((out / (name + ext)).exists() for ext in (".time", ".csv", ".bin")):
            raise FileExistsError(name)
        jobs.append((model, v, name, src, weight, keys))
    for v in results.VERSIONS:
        (out / v).mkdir(parents=True, exist_ok=True)
    if args.retrieval:
        (out / "labels.json").write_bytes(labels)
    for model, v, name, src, weight, keys in jobs:
        if app_hashes(args.driver) != hashes:
            raise ValueError("Driver changed between runs")
        metadata = launch_metadata(hashes, v)
        timing = subprocess.check_output(
            ["dotnet", args.driver, model, weight, src, str(metadata["workers"]), str(metadata["batch"]),
             out / name, metadata["mask"]], env={**os.environ, **metadata["env"]})
        (out / (name + ".time")).write_bytes(timing)
        (out / (name + ".json")).write_bytes(json.dumps(metadata, sort_keys=True).encode())
        log = r10.rows((out / (name + ".csv")).read_bytes())
        expected_bytes = 4 * len(keys) * r10.REFERENCE[model][1]
        if [x["key"] for x in log] != keys or (out / (name + ".bin")).stat().st_size != expected_bytes:
            raise ValueError(name)
        print(name, r10.rows(timing)[0]["ms"], "ms", flush=True)


def csv_bytes(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("ascii")


def vector_stats(work, model, mode, r, rows):
    # Sufficient statistics for offline cosine replay. Raw text and embeddings stay in work.
    size = 4 * r10.REFERENCE[model][1]
    buffers = [(work / (r10.prefix(v, model, mode, 1, r) + ".bin")).read_bytes() for v in results.VERSIONS]
    if any(len(raw) != size * len(rows) for raw in buffers):
        raise ValueError(f"{model}/{mode}/{r}: unexpected vector file size")
    for i, row in enumerate(rows):
        a, b = [raw[i * size:(i + 1) * size] for raw in buffers]
        x, y = [struct.unpack(f"<{size // 4}f", raw) for raw in (a, b)]
        yield dict(model=model, mode=mode, run=r, key=row["key"],
                   baseSha256=sha256(a).hexdigest(), newSha256=sha256(b).hexdigest(),
                   baseSquared=math.fsum(v * v for v in x), newSquared=math.fsum(v * v for v in y),
                   dot=math.fsum(u * v for u, v in zip(x, y)),
                   maxAbs=max(abs(u - v) for u, v in zip(x, y)))


def collect(work, output):
    ref = r10.reference()
    stats = []
    archive = io.BytesIO()
    with ZipFile(archive, "w") as z:
        for model, mode, r, v, name in schedule():
            for ext in (".csv", ".time", ".json"):
                z.writestr(ZipInfo(name + ext), (work / (name + ext)).read_bytes(), compress_type=ZIP_DEFLATED)
            if v == "base":
                stats.extend(vector_stats(work, model, mode, r, ref[model, mode, r]))
        z.writestr(ZipInfo("vectors.csv"), csv_bytes(stats), compress_type=ZIP_DEFLATED)
    # A failed collection must not replace a previously validated report.
    with ZipFile(archive) as z:
        reports(z.read)
    output.mkdir(parents=True, exist_ok=True)
    (output / "records.zip").write_bytes(archive.getvalue())


def valid_digest(value):
    return len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def vector_checks(read, ref):
    # Bind each per-round record to the original input and FP32 digest. New digests
    # may differ only on long inputs, and must repeat exactly across permutations.
    data = iter(r10.rows(read("vectors.csv")))
    seen, hashes, summary = {}, {}, []
    for model, mode, r, v, _ in schedule():
        if v != "base":
            continue
        field = r10.REFERENCE[model][0]
        scores = []
        for expected in ref[model, mode, r]:
            key = expected["key"]
            row = next(data, None)
            if not row or (row["model"], row["mode"], int(row["run"]), row["key"]) != (model, mode, r, key):
                raise ValueError(f"{model}/{mode}/{r}/{key}: missing or unordered vector")
            a, b = row["baseSha256"], row["newSha256"]
            if a != expected[field] or not valid_digest(b) or (int(expected["tokens"]) < 128 and a != b):
                raise ValueError(f"{model}/{mode}/{r}/{key}: unexpected vector digest")
            aa, bb, dot, error = (float(row[k]) for k in ("baseSquared", "newSquared", "dot", "maxAbs"))
            if not all(math.isfinite(x) and x >= 0 for x in (aa, bb, dot, error)):
                raise ValueError(f"{key}: invalid vector statistics")
            norm = max(abs(math.sqrt(aa) - 1), abs(math.sqrt(bb) - 1))
            if norm > 1e-4:
                raise ValueError(f"{key}: norm error {norm}")
            cosine = dot / math.sqrt(aa * bb)
            if not .995 <= cosine <= 1 + 1e-12 or (a == b and (aa != bb or aa != dot or error != 0)):
                raise ValueError(f"{key}: invalid cosine or exact match {cosine}")
            pair = a, b, aa, bb, dot, error
            if seen.setdefault((model, key), pair) != pair:
                raise ValueError(f"{model}/{key}: vector changed between rounds")
            for version, digest in zip(results.VERSIONS, (a, b)):
                name = r10.prefix(version, model, mode, 1, r)
                hashes.setdefault(name, []).append(digest)
            scores.append((a == b, min(1.0, cosine), norm, error))
        exact, cos, norms, errors = zip(*scores)
        if mode == "doc" and all(exact):
            raise ValueError(f"{model}/{r}: no change on long inputs, check the INT8 switch")
        summary.append(dict(model=model, mode=mode, run=r, requests=len(scores), byteExact=sum(exact),
                            minCos=min(cos), meanCos=math.fsum(cos) / len(cos),
                            maxNormError=max(norms), maxAbs=max(errors)))
    if next(data, None) is not None:
        raise ValueError("Unexpected extra vector records")
    return hashes, summary


def inspect(read, ref, hashes, model, mode, r, v):
    name = r10.prefix(v, model, mode, 1, r)
    digests = hashes[name]

    def load(path):
        if path == name + ".sha256":
            return "\n".join(digests).encode("ascii")
        return read(path)

    # Round 10 checks the 8-client window, worker limit, input order, dimensions
    # and token counts. Use only digests already validated by vector_checks.
    target = model, mode, r
    checked = {target: [dict(row, **{r10.REFERENCE[model][0]: digest})
                        for row, digest in zip(ref[target], digests, strict=True)]}
    stats = results.inspect(load, checked, v, model, mode, r)
    raw, = r10.rows(read(name + ".time"))
    timing = {k: float(value) for k, value in raw.items()}
    if (not 0 < timing["first"] <= timing["warmMs"] or timing["loadMs"] <= 0 or
            not 0 < timing["steady"] <= timing["peak"]):
        raise ValueError(f"{name}: impossible load, warmup or working set")
    stats.update(loadMs=timing["loadMs"], firstMs=timing["first"], warmMs=timing["warmMs"],
                 loadedMiB=timing["loaded"], hotMiB=timing["hot"], steadyMiB=timing["steady"],
                 unloadedMiB=timing["unloaded"])
    return stats


def changes(base, current):
    return dict(**results.changes(base, current),
                loadPct=round(100 * (current["loadMs"] / base["loadMs"] - 1), 2),
                steadyDeltaMiB=round(current["steadyMiB"] - base["steadyMiB"], 4))


def reports(read):
    ref = r10.reference()
    hashes, vectors = vector_checks(read, ref)
    apps, runs = None, {}
    for model, mode, r, v, name in schedule():
        meta = json.loads(read(name + ".json"))
        if apps is None:
            apps = meta["sha256"]
            if set(apps) != {"Driver.dll", DLL} or not all(valid_digest(x) for x in apps.values()):
                raise ValueError("Invalid driver or adapter digest")
        if meta != launch_metadata(apps, v):
            raise ValueError(f"{name}: driver or launch configuration changed")
        runs[model, mode, r, v] = inspect(read, ref, hashes, model, mode, r, v)

    rounds, summary, paired = [], [], []
    for model in r10.REFERENCE:
        for mode in results.SCENARIOS:
            rows = ref[model, mode, 0]
            info = dict(model=model, mode=mode, batch=1, requests=len(rows), tokens=sum(int(x["tokens"]) for x in rows))
            medians = {}
            for v in results.VERSIONS:
                series = [runs[model, mode, r, v] for r in results.RUNS]
                for r, run in enumerate(series):
                    rounds.append(dict(tag=v, **info, run=r, **run))
                stats = medians[v] = {k: median(x[k] for x in series) for k in series[0]}
                summary.append(dict(tag=v, **info, runs=len(series), **{k: round(x, 4) for k, x in stats.items()},
                                    **changes(medians["base"], stats),
                                    maxPeakMiB=round(max(x["peakMiB"] for x in series), 4)))
            for r in results.RUNS:
                a, b = [runs[model, mode, r, v] for v in results.VERSIONS]
                row = dict(**info, run=r)
                for key in a:
                    for tag, run in zip(results.VERSIONS, (a, b)):
                        row[tag + key[0].upper() + key[1:]] = run[key]
                paired.append(dict(**row, **changes(a, b)))
    return {"rounds.csv": rounds, "summary.csv": summary, "paired.csv": paired, "vectors.csv": vectors}


def verify(folder, write=False):
    with ZipFile(folder / "records.zip") as z:
        names = [name + ext for *_, name in schedule() for ext in (".csv", ".time", ".json")]
        if z.namelist() != names + ["vectors.csv"] or z.testzip():
            raise ValueError("Invalid or incomplete archive")
        tables = reports(z.read)
    for filename, rows in tables.items():
        path, raw = folder / filename, csv_bytes(rows)
        if write:
            path.write_bytes(raw)
        if path.read_bytes() != raw:
            raise ValueError(f"Report drift: {filename}")
    print(f"PASS {len(tables['rounds.csv'])} runs, {sum(x['requests'] for x in tables['rounds.csv'])} vectors")
    for row in tables["summary.csv"]:
        print(row["model"], row["mode"], row["tag"], f"{row['seconds']:.4f}s ({row['timePct']:+.2f}%)",
              f"P95 {row['p95ms']:.3f}ms ({row['p95Pct']:+.2f}%)",
              f"load {row['loadMs']:.2f}ms peak {row['peakMiB']:.2f}MiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for flag in ("prepare", "run", "retrieval", "collect", "verify"):
        action.add_argument("--" + flag, action="store_true")
    parser.add_argument("--driver", type=Path, default=HERE / "driver/bin/Release/net11.0/Driver.dll")
    parser.add_argument("--source", type=Path, default=WORK / "inputs")
    parser.add_argument("--queries", type=Path, default=WORK / "inputs")
    parser.add_argument("--models", type=Path, default=Path("G:/embed-lab/models"))
    parser.add_argument("--work", type=Path, default=OUT, help="Private outputs for --run, --retrieval and --collect")
    parser.add_argument("--output", type=Path, default=HERE, help="Report directory for --collect or --verify")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.source)
    elif args.run or args.retrieval:
        run(args)
    else:
        if args.collect:
            collect(args.work, args.output)
        verify(args.output, args.collect)


if __name__ == "__main__":
    main()
