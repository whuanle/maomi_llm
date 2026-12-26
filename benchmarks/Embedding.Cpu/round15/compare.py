"""Compare two INT8 JevEmbed builds against round 14's exact per-request vectors."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import os
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from round14 import measure as r14  # noqa: E402

r10, r11 = r14.r10, r14.results
EXTENSIONS = (".csv", ".time", ".json", ".sha256")


def reference():
    ref = r10.reference()
    with ZipFile(r14.HERE / "records.zip") as archive:
        hashes, _ = r14.vector_checks(archive.read, ref)
    # Both builds must match the INT8 column, including the long document inputs.
    for model, mode, r, _, name in r14.schedule():
        hashes[name] = hashes[r10.prefix("new", model, mode, 1, r)]
    return ref, hashes


def inspect(read, ref, hashes, job):
    model, mode, r, version, name = job
    if read(name + ".sha256").decode("ascii").splitlines() != hashes[name]:
        raise ValueError(f"{name}: vector digest differs from round 14 INT8")
    stats = r14.inspect(read, ref, hashes, model, mode, r, version)
    stats["elapsedMs"] = stats["seconds"] * 1000
    stats["totalMs"] = stats["loadMs"] + stats["warmMs"] + stats["elapsedMs"]
    return stats


def run(args):
    ref, hashes = reference()
    work = args.work / "quick" if args.quick else args.work
    if not args.quick and sha256(args.base.read_bytes()).digest() == sha256(args.new.read_bytes()).digest():
        raise ValueError("The two JevEmbed assemblies must differ")
    jobs = []
    for job in r14.schedule():
        model, mode, r, version, name = job
        if args.quick and (mode, r, version) != ("doc", 0, "new"):
            continue
        source = args.source / f"{model}-{mode}-{r}.tsv"
        warm = b"\n".join(source.read_bytes().splitlines()[:2])
        if sha256(warm).hexdigest() != "bcc47efac808b43a65b17cd6ae9f1991b275b871744a67be6e4239b37ace28c7":
            raise ValueError(f"{source}: unexpected warmups")
        if r14.input_keys(source) != [row["key"] for row in ref[model, mode, r]]:
            raise ValueError(f"{source}: unexpected input order")
        weight = args.models / model / "model.safetensors"
        if not weight.is_file():
            raise FileNotFoundError(weight)
        if any((work / (name + ext)).exists() for ext in (*EXTENSIONS, ".bin")):
            raise FileExistsError(name)
        jobs.append((job, source, weight))

    apps = {}
    for version in ("new",) if args.quick else r11.VERSIONS:
        dll = getattr(args, version)
        app = work / "app" / version
        if app.resolve().is_relative_to(args.driver.resolve().parent):
            raise ValueError("Keep the work directory outside the driver build")
        shutil.copytree(args.driver.parent, app)
        shutil.copyfile(dll, app / r14.DLL)
        driver = app / args.driver.name
        apps[version] = driver, r14.launch_metadata(r14.app_hashes(driver), "new")
        (work / version).mkdir(parents=True, exist_ok=True)

    for job, source, weight in jobs:
        model, _, _, version, name = job
        driver, meta = apps[version]
        if r14.app_hashes(driver) != meta["sha256"]:
            raise ValueError(f"{name}: build changed")
        binary = work / (name + ".bin")
        try:
            timing = subprocess.check_output(
                ["dotnet", driver, model, weight, source, str(meta["workers"]), str(meta["batch"]),
                 work / name, meta["mask"]], env={**os.environ, **meta["env"]})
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
        stats = inspect(lambda path: (work / path).read_bytes(), ref, hashes, job)
        print(name, json.dumps(stats), flush=True)


def changes(base, current):
    return dict(**r14.changes(base, current),
                warmPct=round(100 * (current["warmMs"] / base["warmMs"] - 1), 2),
                totalPct=round(100 * (current["totalMs"] / base["totalMs"] - 1), 2),
                unloadedDeltaMiB=round(current["unloadedMiB"] - base["unloadedMiB"], 4))


def reports(archive):
    names = [name + ext for *_, name in r14.schedule() for ext in EXTENSIONS]
    if archive.namelist() != names or archive.testzip():
        raise ValueError("Incomplete or unexpected archive")
    ref, hashes = reference()
    apps, runs = {}, {}
    for job in r14.schedule():
        model, mode, r, version, name = job
        meta = json.loads(archive.read(name + ".json"))
        app = apps.setdefault(version, meta["sha256"])
        if (set(app) != {"Driver.dll", r14.DLL} or not all(r14.valid_digest(x) for x in app.values())
                or meta != r14.launch_metadata(app, "new")):
            raise ValueError(f"{name}: unexpected build or launch configuration")
        runs[model, mode, r, version] = inspect(archive.read, ref, hashes, job)
    if apps["base"]["Driver.dll"] != apps["new"]["Driver.dll"]:
        raise ValueError("Driver changed between builds")
    if apps["base"][r14.DLL] == apps["new"][r14.DLL]:
        raise ValueError("The two JevEmbed assemblies must differ")

    rounds, summary, paired = [], [], []
    for model in r10.REFERENCE:
        for mode in r11.SCENARIOS:
            rows = ref[model, mode, 0]
            info = dict(model=model, mode=mode, batch=1, requests=len(rows),
                        tokens=sum(int(row["tokens"]) for row in rows))
            medians = {}
            for version in r11.VERSIONS:
                series = [runs[model, mode, r, version] for r in r11.RUNS]
                for r, stats in enumerate(series):
                    rounds.append(dict(tag=version, **info, run=r, **stats))
                # Take the median of per-run totals, not a sum of separate medians.
                values = medians[version] = {k: median(x[k] for x in series) for k in series[0]}
                summary.append(dict(tag=version, **info, runs=len(series),
                                    **{k: round(v, 4) for k, v in values.items()},
                                    **changes(medians["base"], values),
                                    maxPeakMiB=round(max(x["peakMiB"] for x in series), 4)))
            for r in r11.RUNS:
                a, b = (runs[model, mode, r, v] for v in r11.VERSIONS)
                if a["controlledBytes"] != b["controlledBytes"]:
                    raise ValueError("Admission budget changed")
                pair = dict(**info, run=r)
                for key in a:
                    for tag, stats in zip(r11.VERSIONS, (a, b)):
                        pair[tag + key[0].upper() + key[1:]] = stats[key]
                paired.append(dict(**pair, **changes(a, b)))
    return {"rounds.csv": rounds, "summary.csv": summary, "paired.csv": paired}


def collect(work, output):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for *_, name in r14.schedule():
            for ext in EXTENSIONS:
                path = name + ext
                archive.writestr(ZipInfo(path), (work / path).read_bytes(), compress_type=ZIP_DEFLATED)
    with ZipFile(buffer) as archive:
        tables = reports(archive)
    output.mkdir(parents=True, exist_ok=True)
    (output / "records.zip").write_bytes(buffer.getvalue())
    for filename, rows in tables.items():
        (output / filename).write_bytes(r14.csv_bytes(rows))


def verify(output):
    with ZipFile(output / "records.zip") as archive:
        tables = reports(archive)
    for filename, rows in tables.items():
        if (output / filename).read_bytes().replace(b"\r\n", b"\n") != r14.csv_bytes(rows):
            raise ValueError(f"Report drift: {filename}")
    runs = tables["rounds.csv"]
    print(f"PASS {len(runs)} runs, {sum(x['requests'] for x in runs)} exact round 14 INT8 vectors")
    for x in tables["summary.csv"]:
        print(x["model"], x["mode"], x["tag"], f"load {x['loadMs']:.2f} warm {x['warmMs']:.2f}",
              f"elapsed {x['elapsedMs']:.2f} p95 {x['p95ms']:.2f} total {x['totalMs']:.2f} ms",
              f"({x['totalPct']:+.2f}%) steady {x['steadyMiB']:.2f} peak {x['peakMiB']:.2f}",
              f"unloaded {x['unloadedMiB']:.2f} MiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    for flag in ("run", "collect", "verify"):
        action.add_argument("--" + flag, action="store_true")
    parser.add_argument("--quick", action="store_true", help="Run only new, doc, round 0 in WORK/quick")
    for version in r11.VERSIONS:
        parser.add_argument("--" + version, type=Path, help=r14.DLL)
    parser.add_argument("--driver", type=Path, default=r14.HERE / "driver/bin/Release/net11.0/Driver.dll")
    parser.add_argument("--source", type=Path, default=r14.WORK / "inputs")
    parser.add_argument("--models", type=Path, default=Path("G:/embed-lab/models"))
    parser.add_argument("--work", type=Path, default=r14.ROOT / "artifacts/r15/measure")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if args.run or args.quick:
        if args.collect or args.verify:
            parser.error("--quick cannot be combined with --collect or --verify")
        if not args.new or (not args.quick and not args.base):
            parser.error("--run requires --base and --new, --quick requires --new")
        run(args)
    elif args.collect or args.verify:
        if args.collect:
            collect(args.work, args.output)
        verify(args.output)
    else:
        parser.error("Choose --run, --quick, --collect or --verify")


if __name__ == "__main__":
    main()
