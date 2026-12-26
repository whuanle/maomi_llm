"""Repeat the KaLM query workload in both orders for each input permutation."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from micro import HERE, r15

r14 = r15.r14
MODEL = "jevembed-kalm-mini"


def schedule():
    for i in range(6):
        for tag in ("base", "new")[::(-1 if i % 2 else 1)]:
            r = i % 3
            name = r15.r10.prefix(tag, MODEL, "query", 1, r)
            yield i, (MODEL, "query", r, tag, name)


def repeat(args):
    ref, _ = r15.reference()
    with (TemporaryDirectory() as tmp, ZipFile(args.output / "records.zip") as original,
          ZipFile(args.output / "queries.zip", "x", ZIP_DEFLATED) as out):
        for i, (model, mode, r, tag, name) in schedule():
            driver = args.app / tag / "Driver.dll"
            meta = json.loads(original.read(name + ".json"))
            if r14.launch_metadata(r14.app_hashes(driver), "new") != meta:
                raise ValueError(name)
            source = args.source / f"{model}-query-{r}.tsv"
            warm = b"\n".join(source.read_bytes().splitlines()[:2])
            if (sha256(warm).hexdigest() != "bcc47efac808b43a65b17cd6ae9f1991b275b871744a67be6e4239b37ace28c7"
                    or r14.input_keys(source) != [x["key"] for x in ref[model, mode, r]]):
                raise ValueError(source)
            dest = Path(tmp) / f"{tag}-{i}"
            timing = subprocess.check_output(
                ["dotnet", driver, model, args.models / model / "model.safetensors", source,
                 str(meta["workers"]), str(meta["batch"]), dest, meta["mask"]], env={**os.environ, **meta["env"]})
            data = dest.with_suffix(".bin").read_bytes()
            size = 4 * r15.r10.REFERENCE[model][1]
            digests = [sha256(data[j:j + size]).hexdigest() for j in range(0, len(data), size)]
            out.writestr(f"{i}/{name}.json", json.dumps(meta, sort_keys=True))
            out.writestr(f"{i}/{name}.sha256", "\n".join(digests))
            out.writestr(f"{i}/{name}.time", timing)
            out.write(dest.with_suffix(".csv"), f"{i}/{name}.csv")
            print(i, tag, flush=True)


def verify(folder, collect=False):
    ref, hashes = r15.reference()
    table = []
    with ZipFile(folder / "queries.zip") as z, ZipFile(folder / "records.zip") as original:
        if z.testzip() or len(z.namelist()) != 48:
            raise ValueError("Invalid query archive")
        for i, job in schedule():
            name = job[-1] + ".json"
            if z.read(f"{i}/{name}") != original.read(name):
                raise ValueError("Benchmark configuration changed")
            stats = r15.inspect(lambda path: z.read(f"{i}/{path}"), ref, hashes, job)
            table.append(dict(pair=i, run=job[2], tag=job[3], **stats))
    for key in ("elapsedMs", "p95ms", "cpuSeconds"):
        a, b = (median(x[key] for x in table if x["tag"] == v) for v in ("base", "new"))
        print(f"KaLM query repeat {key}: {a:.3f} -> {b:.3f}, {100 * (b / a - 1):+.2f}%")
    path = folder / "queries.csv"
    if collect:
        path.write_bytes(r14.csv_bytes(table))
    if path.read_bytes().replace(b"\r\n", b"\n") != r14.csv_bytes(table):
        raise ValueError("Query repeat table changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, help="app directory from round15/compare.py --run")
    parser.add_argument("--source", type=Path, default=r14.WORK / "inputs")
    parser.add_argument("--models", type=Path, default=Path("G:/embed-lab/models"))
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if args.app:
        repeat(args)
    verify(args.output, bool(args.app))
