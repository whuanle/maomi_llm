"""Compare four concurrent, near-limit JevEmbed documents or verify a text-free archive."""
import argparse
import base64
import csv
from hashlib import sha256
import io
import math
import os
from pathlib import Path
import shutil
from statistics import median
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round11"))
import compare

r10 = compare.results.r10
VERSIONS = compare.results.VERSIONS
RUNS = range(3)
OUT = HERE.parents[2] / "artifacts/r12/longdocs"
# run.key of each joined text, so offline checks need no access to MLQA.
KEYS = (
    "2be917ba708f5bf18ebbd15e0ff6428b23e7cbb7ff866d8c35bb29f6dca6e5ec",
    "102359184c3cb4eb73b7aaf7301f3643bc3120b5b0294ed88829d2894bb44b46",
    "ad3c7aab89cc9fa5e33da82d5e6a75c86639fbf7142271dff33870d10dd897e2",
    "38c43eee018165718152662fab10b2c969358e4751bd60d64abdf3850403f333",
)


def documents(run, model, ref):
    docs = dict(run.read(model, "doc", 0))
    pool = sorted(((int(x["tokens"]), x["key"]) for x in ref[model, "doc", 0]), reverse=True)
    if (len(docs) != 32 or set(docs) != {key for _, key in pool}
            or any(run.key(text) != key for key, text in docs.items())):
        raise ValueError(f"{model}: changed MLQA corpus")
    rows = [("warm", text) for _, text in run.read(model, "warm")[:2]]
    for expected in KEYS:
        # Longest remaining paragraphs first. Reserve headroom for tokenization at joins.
        budget, parts = 1000, []
        for size, key in pool.copy():
            if size <= budget:
                parts.append(docs[key])
                pool.remove((size, key))
                budget -= size
        text = "\n\n".join(parts)
        if run.key(text) != expected:
            raise ValueError(f"{model}: changed joined document {expected}")
        rows.append((expected, text))
    return "".join(k + "\t" + base64.b64encode(t.encode()).decode() + "\n" for k, t in rows)


def digests(model, data):
    size = 4 * r10.REFERENCE[model][1]
    if len(data) != size * len(KEYS) or any(not math.isfinite(v) for v, in struct.iter_unpack("<f", data)):
        raise ValueError(f"{model}: incomplete or non-finite vectors")
    hashes = [sha256(data[i:i + size]).hexdigest() for i in range(0, len(data), size)]
    return ("\n".join(hashes + [sha256(data).hexdigest()]) + "\n").encode("ascii")


def inspect(model, files, reference):
    timing, = r10.rows(files[".time"])
    ms, cpu = float(timing["ms"]), float(timing["cpu"])
    if min(ms, cpu) <= 0 or any(not math.isfinite(float(x)) or float(x) < 0 for x in timing.values()):
        raise ValueError(f"{model}: invalid process times")
    rows = r10.rows(files[".csv"])
    tokens = []
    for i, (x, key) in enumerate(zip(rows, KEYS, strict=True)):
        n = int(x["tokens"])
        if (x["key"] != key or not 930 <= n <= 1024 or x["truncated"] != "False"
                or int(x["dim"]) != r10.REFERENCE[model][1] or int(x["batch"]) != i
                or float(x["submit"]) != 0 or not 0 <= float(x["start"]) < float(x["end"]) <= ms + .001):
            raise ValueError(f"{model}: invalid document {i}")
        tokens.append(n)
    starts = [float(x["start"]) for x in rows]
    if starts != sorted(starts) or max(starts) >= min(float(x["end"]) for x in rows):
        raise ValueError(f"{model}: expected four overlapping requests")
    hashes = files[".sha256"].decode("ascii").splitlines()
    if len(hashes) != len(KEYS) + 1 or any(len(h) != 64 or len(bytes.fromhex(h)) != 32 for h in hashes):
        raise ValueError(f"{model}: invalid vector or whole-output SHA-256")
    if reference.setdefault(model, (tokens, hashes)) != (tokens, hashes):
        raise ValueError(f"{model}: token counts or output SHA-256 changed")
    return ms / 1000, cpu / 1000


def schedule():
    for r in RUNS:
        for m, model in enumerate(r10.REFERENCE):
            for v in VERSIONS[::(-1 if (r + m) % 2 else 1)]:
                yield model, r, v, f"{v}/{model}-r{r}"


def measure(driver, paths, out):
    sys.path.insert(0, str(HERE.parent / "round7"))
    import run7
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0")
    with TemporaryDirectory(dir=out) as folder, ZipFile(out / "records.zip", "x", ZIP_DEFLATED) as z:
        tmp = Path(folder)
        run7.exp = tmp  # Keep the MLQA fallback extraction private to this run.
        run7.select_inputs()
        run, ref = run7.lab.run, r10.reference()
        for model in r10.REFERENCE:
            (tmp / f"{model}.tsv").write_text(documents(run, model, ref), encoding="utf8")
        for v, path in paths.items():
            shutil.copytree(driver, tmp / v)
            dll = tmp / v / compare.ASSEMBLY
            shutil.copyfile(path, dll)
            print(v, sha256(dll.read_bytes()).hexdigest(), flush=True)
        reference, vectors = {}, {}
        for model, r, v, stem in schedule():
            dest = tmp / stem
            timing = subprocess.check_output(["dotnet", tmp / v / "Driver.dll", model,
                                              run.root / model / "model.safetensors", tmp / f"{model}.tsv",
                                              "4", "1", dest, "55"], env=env)
            data = Path(str(dest) + ".bin").read_bytes()
            if vectors.setdefault(model, data) != data:
                raise ValueError(f"{stem}: raw FP32 bytes changed")
            files = {".time": timing, ".csv": Path(str(dest) + ".csv").read_bytes(),
                     ".sha256": digests(model, data)}
            seconds, cpu = inspect(model, files, reference)
            for ext, content in files.items():
                z.writestr(stem + ext, content)
            print(stem, f"{seconds:.4f}s CPU {cpu:.4f}s", flush=True)


def verify(out, write=False):
    runs, reference = {}, {}
    with ZipFile(out / "records.zip") as z:
        extensions = (".time", ".csv", ".sha256")
        names = [stem + ext for *_, stem in schedule() for ext in extensions]
        if z.namelist() != names:
            raise ValueError("Missing, reordered or unexpected records")
        for model, r, v, stem in schedule():
            runs[model, r, v] = inspect(model, {ext: z.read(stem + ext) for ext in extensions}, reference)

    table = io.StringIO()
    for m, model in enumerate(r10.REFERENCE):
        tokens, hashes = reference[model]
        row = dict(model=model, requests=len(tokens), tokens=sum(tokens))
        for r in RUNS:
            for v in VERSIONS:
                row[f"{v}Seconds{r}"] = round(runs[model, r, v][0], 7)
        for i, (name, pct) in enumerate((("Seconds", "timePct"), ("CpuSeconds", "cpuPct"))):
            base, new = (median(runs[model, r, v][i] for r in RUNS) for v in VERSIONS)
            row["base" + name], row["new" + name] = round(base, 7), round(new, 7)
            row[pct] = round(100 * (new / base - 1), 2)
        row["sha256"] = hashes[-1]
        if m == 0:
            writer = csv.DictWriter(table, fieldnames=row.keys(), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
    path, raw = out / "summary.csv", table.getvalue().encode()
    if write:
        path.write_bytes(raw)
    if path.read_bytes() != raw:
        raise ValueError(f"Summary drift: {path}")
    print(table.getvalue(), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--new", type=Path)
    parser.add_argument("--driver", type=Path, default=HERE.parent / "round10/driver/bin/Release/net11.0")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        if args.base or args.new:
            parser.error("--verify does not accept assembly paths")
        verify(args.output or HERE / "longdocs")
    else:
        if not args.base or not args.new:
            parser.error("pass both --base and --new, or use --verify")
        measure(args.driver, dict(base=args.base, new=args.new), args.output or OUT)
        verify(args.output or OUT, write=True)
