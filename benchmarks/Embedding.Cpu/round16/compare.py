"""Round 16. Compare on-demand and read-only mapped INT8 weights in the same build."""
import argparse
from hashlib import file_digest, sha256
import io
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from round15 import compare as r15  # noqa: E402

r10, r11, r14 = r15.r10, r15.r11, r15.r14
WORK = r14.ROOT / "artifacts/r16"
PRIVATE = ("privateLoadedMiB", "privateHotMiB", "privateSteadyMiB", "privateUnloadedMiB")
TIMING = "ms cpu allocated before loadMs loaded sessions warmMs hot steady peak unloaded first firstRss high".split()
WARM = "bcc47efac808b43a65b17cd6ae9f1991b275b871744a67be6e4239b37ace28c7"


CACHE = {
    "jevembed-kalm-mini": (323592192, "536b4c35c7684c97858b8cbb9aa40ecc7d919a5ae774285d0435fc02ae521f64"),
    "jevembed-qwen3-0.6b": (262766592, "2ec4fa37b5da3d46b71f0b2a85e113fc86ee1c2d9941cd1e93dab34acecd6b94"),
}


def check_cache(folder):
    for model, (size, digest) in CACHE.items():
        path = folder / f"{model}.int8"
        with path.open("rb") as f:
            if path.stat().st_size != size or file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"{model}: unexpected INT8 cache")


def schedule():
    yield from r14.schedule()
    for r in r11.RUNS:
        for i, model in enumerate(r10.REFERENCE):
            for v in r11.VERSIONS[::(-1 if (r + i) % 2 else 1)]:
                yield model, "first", r, v, r10.prefix(v, model, "first", 1, r)


def reference():
    ref, hashes = r15.reference()
    for model, mode, r, v, name in schedule():
        if mode == "first":
            docs = ref[model, "doc", 0]
            pos, = [i for i, x in enumerate(docs) if x["tokens"] == "262"]
            ref[model, mode, r] = [docs[pos]] * 4
            hashes[name] = [hashes[r10.prefix(v, model, "doc", 1, 0)][pos]] * 4
    return ref, hashes


def metadata(app, mode, v):
    meta = r14.launch_metadata(app, "new")
    meta["env"]["MAOMI_BENCH_JEV_MAP"] = str(int(v == "new"))
    if mode == "first":
        meta["workers"] = 1
    return meta


def inspect(read, ref, hashes, job):
    model, mode, r, v, name = job
    raw, = r10.rows(read(name + ".time"))
    rows = r10.rows(read(name + ".csv"))
    if (set(raw) != set(TIMING).union(PRIVATE) or
            any(set(x) != set("key tokens truncated submit start end dim batch".split()) for x in rows)):
        raise ValueError(f"{name}: unexpected fields")
    t = {k: float(x) for k, x in raw.items()}
    if (not all(math.isfinite(x) and x >= 0 for x in t.values()) or
            not 0 < t["first"] <= t["warmMs"] or not 0 < t["steady"] <= t["peak"] or
            min(t[k] for k in ("loadMs", "cpu", "high", *PRIVATE)) <= 0):
        raise ValueError(f"{name}: invalid timing or memory measurements")
    if mode != "first":
        stats = r15.inspect(read, ref, hashes, job)
    else:
        if read(name + ".sha256").decode("ascii").splitlines() != hashes[name]:
            raise ValueError(f"{name}: first document differs from round 14 INT8")
        durations, previous = [], 0
        for i, (x, expected) in enumerate(zip(rows, ref[model, mode, r], strict=True)):
            start, end = float(x["start"]), float(x["end"])
            if (x["key"] != expected["key"] or x["tokens"] != "262" or x["truncated"] != "False"
                    or int(x["dim"]) != r10.REFERENCE[model][1] or int(x["batch"]) != i
                    or float(x["submit"]) != 0 or not previous <= start < end <= t["ms"] + .001):
                raise ValueError(f"{name}: invalid first document or overlapping requests")
            durations.append(round(end - start, 5))
            previous = end
        stats = dict(loadMs=t["loadMs"], warmMs=t["warmMs"], firstDocMs=durations[0],
                     hotDocMs=median(durations[1:]), loadWarmFirstMs=t["loadMs"] + t["warmMs"] + durations[0],
                     controlledBytes=int(raw["high"]), peakMiB=t["peak"], steadyMiB=t["steady"])
    stats.update({k: t[k] for k in PRIVATE})
    return stats


def run(args):
    ref, hashes = reference()
    app = r14.app_hashes(args.driver)
    check_cache(args.cache)
    work = args.work
    for v in r11.VERSIONS:
        (work / v).mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work) as tmp:
        jobs = []
        for job in schedule():
            model, mode, r, v, name = job
            source = args.source / f"{model}-{mode}-{r}.tsv"
            if mode == "first":
                docs = args.source / f"{model}-doc-0.tsv"
                lines = docs.read_bytes().splitlines()
                pos = r14.input_keys(docs).index(ref[model, mode, r][0]["key"])
                source = Path(tmp) / f"{model}.tsv"
                source.write_bytes(b"\n".join(lines[:2] + [lines[pos + 2]] * 4) + b"\n")
            warm = b"\n".join(source.read_bytes().splitlines()[:2])
            if sha256(warm).hexdigest() != WARM or r14.input_keys(source) != [x["key"] for x in ref[model, mode, r]]:
                raise ValueError(f"{name}: warmup or request drift")
            weight = args.models / model / "model.safetensors"
            if not weight.is_file():
                raise FileNotFoundError(weight)
            if any((work / (name + ext)).exists() for ext in (*r15.EXTENSIONS, ".bin")):
                raise FileExistsError(name)
            jobs.append((job, source, weight))

        for job, source, weight in jobs:
            model, mode, r, v, name = job
            if r14.app_hashes(args.driver) != app:
                raise ValueError(f"{name}: build changed")
            meta = metadata(app, mode, v)
            env = {**os.environ, **meta["env"], "MAOMI_BENCH_JEV_DIR": str(args.cache.resolve())}
            binary = work / (name + ".bin")
            try:
                timing = subprocess.check_output(
                    ["dotnet", args.driver, model, weight, source, str(meta["workers"]), "1",
                     work / name, meta["mask"]], env=env)
                raw = binary.read_bytes()
            finally:
                binary.unlink(missing_ok=True)
            size = 4 * r10.REFERENCE[model][1]
            if len(raw) != size * len(hashes[name]):
                raise ValueError(f"{name}: invalid vector size")
            digests = [sha256(raw[i:i + size]).hexdigest() for i in range(0, len(raw), size)]
            (work / (name + ".sha256")).write_bytes("\n".join(digests).encode("ascii"))
            (work / (name + ".time")).write_bytes(timing)
            (work / (name + ".json")).write_bytes(json.dumps(meta, sort_keys=True).encode())
            stats = inspect(lambda p: (work / p).read_bytes(), ref, hashes, job)
            print(name, json.dumps(stats), flush=True)
    check_cache(args.cache)


def changes(a, b, mode):
    if mode == "first":
        delta = {k[:-2] + "Pct": round(100 * (b[k] / a[k] - 1), 2)
                 for k in ("loadMs", "warmMs", "firstDocMs", "hotDocMs", "loadWarmFirstMs")}
    else:
        delta = r15.changes(a, b)
    delta.update({k[:-3] + "DeltaMiB": round(b[k] - a[k], 4) for k in PRIVATE})
    return delta


def reports(z):
    if z.namelist() != [name + ext for *_, name in schedule() for ext in r15.EXTENSIONS] or z.testzip():
        raise ValueError("Incomplete or unexpected archive")
    ref, hashes = reference()
    app, runs = None, {}
    for job in schedule():
        model, mode, r, v, name = job
        meta = json.loads(z.read(name + ".json"))
        if app is None:
            app = meta["sha256"]
            if set(app) != {"Driver.dll", r14.DLL} or not all(r14.valid_digest(x) for x in app.values()):
                raise ValueError("Invalid build digest")
        if meta != metadata(app, mode, v):
            raise ValueError(f"{name}: build or launch configuration changed")
        runs[model, mode, r, v] = inspect(z.read, ref, hashes, job)

    tables = {key: [] for key in ("rounds.csv", "summary.csv", "paired.csv", "first.csv", "first-summary.csv")}
    for model in r10.REFERENCE:
        for mode in (*r11.SCENARIOS, "first"):
            first = mode == "first"
            rows = ref[model, mode, 0]
            info = dict(model=model, mode=mode, batch=1, requests=len(rows), tokens=sum(int(x["tokens"]) for x in rows))
            for r in r11.RUNS:
                a, b = (runs[model, mode, r, v] for v in r11.VERSIONS)
                if a["controlledBytes"] != b["controlledBytes"]:
                    raise ValueError(f"{model}/{mode}/{r}: admission budget changed")
                if not first:
                    pair = dict(**info, run=r)
                    for key in a:
                        for tag, stats in zip(r11.VERSIONS, (a, b)):
                            pair[tag + key[0].upper() + key[1:]] = stats[key]
                    tables["paired.csv"].append(dict(**pair, **changes(a, b, mode)))
            medians = {}
            for v in r11.VERSIONS:
                series = [runs[model, mode, r, v] for r in r11.RUNS]
                for r, stats in enumerate(series):
                    tables["first.csv" if first else "rounds.csv"].append(dict(tag=v, **info, run=r, **stats))
                values = medians[v] = {k: median(x[k] for x in series) for k in series[0]}
                tables["first-summary.csv" if first else "summary.csv"].append(
                    dict(tag=v, **info, runs=len(series), **{k: round(x, 4) for k, x in values.items()},
                         **changes(medians["base"], values, mode), maxPeakMiB=round(max(x["peakMiB"] for x in series), 4)))
    return tables


def collect(work, output):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as z:
        for *_, name in schedule():
            for ext in r15.EXTENSIONS:
                path = name + ext
                z.writestr(ZipInfo(path), (work / path).read_bytes(), compress_type=ZIP_DEFLATED)
    with ZipFile(buffer) as z:
        tables = reports(z)
    output.mkdir(parents=True, exist_ok=True)
    (output / "records.zip").write_bytes(buffer.getvalue())
    for filename, rows in tables.items():
        (output / filename).write_bytes(r14.csv_bytes(rows))


def verify(output):
    with ZipFile(output / "records.zip") as z:
        tables = reports(z)
    for filename, rows in tables.items():
        if (output / filename).read_bytes().replace(b"\r\n", b"\n") != r14.csv_bytes(rows):
            raise ValueError(f"Report drift: {filename}")
    runs = tables["rounds.csv"] + tables["first.csv"]
    print(f"PASS {len(runs)} runs, {sum(x['requests'] for x in runs)} exact round 14 INT8 vectors")
    for x in tables["summary.csv"] + tables["first-summary.csv"]:
        metric = "loadWarmFirstMs" if x["mode"] == "first" else "totalMs"
        print(x["model"], x["mode"], x["tag"], f"{metric} {x[metric]:.2f}",
              f"private steady {x['privateSteadyMiB']:.2f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for flag in ("run", "collect", "verify"):
        action.add_argument("--" + flag, action="store_true")
    parser.add_argument("--driver", type=Path, default=HERE / "driver/bin/Release/net11.0/Driver.dll")
    parser.add_argument("--source", type=Path, default=r14.WORK / "inputs")
    parser.add_argument("--models", type=Path, default=Path("G:/embed-lab/models"))
    parser.add_argument("--work", type=Path, default=WORK / "measure")
    parser.add_argument("--cache", type=Path, default=WORK / "cache")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if args.run:
        run(args)
    else:
        if args.collect:
            collect(args.work, args.output)
        verify(args.output)
