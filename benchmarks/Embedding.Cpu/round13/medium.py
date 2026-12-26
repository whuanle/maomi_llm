"""Replay only 128..511-token documents from a completed round11/compare.py experiment."""
import argparse
from base64 import b64decode
import csv
from hashlib import sha256
import io
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from round11 import results

r10 = results.r10
r10.SERIES["medium"] = (3, {"doc": 22}, (1,))
DLL = "Maomi.LLM.Runtime.Embedding.JevEmbed.dll"


def selected():
    ref = r10.reference()
    for model in r10.REFERENCE:
        for r in results.RUNS:
            key = model, "doc", r
            rows = [row for row in ref[key] if 128 <= int(row["tokens"]) <= 511]
            if len(rows) != 22 or sum(int(row["tokens"]) for row in rows) != 5705:
                raise ValueError(key)
            ref[key] = rows
    return ref


def schedule():
    for r in results.RUNS:
        for i, model in enumerate(r10.REFERENCE):
            for v in results.VERSIONS[::1 if (r + i) % 2 else -1]:
                yield model, r, v, r10.prefix(v, model, "doc", 1, r)


def run(source, models, output):
    ref = selected()
    env = dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="4")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp, ZipFile(output / "medium.zip", "x", ZIP_DEFLATED) as z:
        prefix = str(Path(tmp) / "doc")
        text = Path(tmp) / "docs.tsv"
        for version in results.VERSIONS:
            z.writestr(version + ".dll.sha256", sha256((source / version / "app" / DLL).read_bytes()).hexdigest())
        for model, r, v, stem in schedule():
            lines = (source / f"{model}-doc-{r}.tsv").read_text(encoding="utf8").splitlines()
            docs = dict(line.split("\t") for line in lines[2:])
            rows = lines[:2]
            for row in ref[model, "doc", r]:
                key = row["key"]
                if sha256(b"1226:" + b64decode(docs[key], validate=True)).hexdigest() != key:
                    raise ValueError(key)
                rows.append(key + "\t" + docs[key])
            text.write_text("\n".join(rows) + "\n", encoding="ascii")
            timing = subprocess.check_output(["dotnet", source / v / "app/Driver.dll", model,
                                              models / model / "model.safetensors", text, "4", "1", prefix, "55"], env=env)
            data = Path(prefix + ".bin").read_bytes()
            size = 4 * r10.REFERENCE[model][1]
            if len(data) != 22 * size:
                raise ValueError(stem)
            hashes = [sha256(data[i:i + size]).hexdigest() for i in range(0, len(data), size)]
            z.writestr(stem + ".time", timing)
            z.write(prefix + ".csv", stem + ".csv")
            z.writestr(stem + ".sha256", "\n".join(hashes) + "\n")
            print(stem, r10.rows(timing)[0]["ms"], flush=True)


def verify(folder, write=False):
    ref, runs = selected(), {}
    with ZipFile(folder / "medium.zip") as z:
        expected = [v + ".dll.sha256" for v in results.VERSIONS]
        expected.extend(name + ext for *_, name in schedule() for ext in (".time", ".csv", ".sha256"))
        if z.namelist() != expected or z.testzip():
            raise ValueError("Unexpected medium archive")
        for model, r, v, stem in schedule():
            def read(name):
                return z.read(v + "/" + name.split("/", 1)[1])
            runs[model, r, v] = r10.inspect(read, ref, "medium", model, "doc", 1, r)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["model", "run", "baseSeconds", "newSeconds", "timePct", "baseCpuSeconds", "newCpuSeconds",
                     "cpuPct", "baseP95ms", "newP95ms", "p95Pct"])
    for model in r10.REFERENCE:
        for r in (*results.RUNS, "median"):
            row = [model, r]
            for key in ("seconds", "cpuSeconds", "p95ms"):
                a, b = (median(runs[model, i, v][key] for i in results.RUNS) if r == "median"
                        else runs[model, r, v][key] for v in results.VERSIONS)
                row.extend([round(a, 5), round(b, 5), round(100 * (b / a - 1), 2)])
            writer.writerow(row)
    path = folder / "medium.csv"
    if write:
        path.write_bytes(buf.getvalue().encode())
    if path.read_bytes() != buf.getvalue().encode():
        raise ValueError("Medium summary drift")
    print(buf.getvalue(), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--models", type=Path, default=Path("G:/embed-lab/models"))
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if args.source:
        run(args.source, args.models, args.output)
    verify(args.output, bool(args.source))
