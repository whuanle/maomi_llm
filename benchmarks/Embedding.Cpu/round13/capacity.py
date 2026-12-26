"""Independent six-core capacity run. Does not replace the four-core acceptance workload."""
import argparse
import csv
from hashlib import sha256
import io
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from medium import HERE, DLL, r10, results


def schedule():
    for r in results.RUNS:
        for model in list(r10.REFERENCE)[::1 if r % 2 == 0 else -1]:
            yield model, r, r10.prefix("docs", model, "doc", 1, r)


def run(args):
    env = dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="6")
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp, ZipFile(args.output / "six.zip", "x", ZIP_DEFLATED) as z:
        app = Path(tmp) / "app"
        shutil.copytree(HERE.parent / "round10/driver/bin/Release/net11.0", app)
        shutil.copyfile(args.source / "new/app" / DLL, app / DLL)
        z.writestr("new.dll.sha256", sha256((app / DLL).read_bytes()).hexdigest())
        for model, r, stem in schedule():
            text = args.source / f"{model}-doc-{r}.tsv"
            out = str(Path(tmp) / "result")
            timing = subprocess.check_output(["dotnet", app / "Driver.dll", model,
                                              args.models / model / "model.safetensors", text,
                                              "6", "1", out, "555", "6"], env=env)
            blob = Path(out + ".bin").read_bytes()
            main = args.source / "new" / Path(stem).name
            if blob != Path(str(main) + ".bin").read_bytes():
                raise ValueError(f"{stem}: six-core output differs from four-core run")
            size = 4 * r10.REFERENCE[model][1]
            hashes = [sha256(blob[i:i + size]).hexdigest() for i in range(0, len(blob), size)]
            z.writestr(stem + ".time", timing)
            z.write(out + ".csv", stem + ".csv")
            z.writestr(stem + ".sha256", "\n".join(hashes) + "\n")
            print(stem, r10.rows(timing)[0]["ms"], flush=True)


def verify(dest, write=False):
    ref, runs = r10.reference(), {}
    with ZipFile(dest / "six.zip") as z:
        expected = ["new.dll.sha256", *(stem + ext for _, _, stem in schedule()
                                       for ext in (".time", ".csv", ".sha256"))]
        if z.namelist() != expected or z.testzip():
            raise ValueError("Unexpected six-core archive")
        for model, r, stem in schedule():
            runs[model, r] = r10.inspect(z.read, ref, "docs", model, "doc", 1, r, worker_limit=6)
            rows = r10.rows(z.read(stem + ".csv"))
            if max(float(x["start"]) for x in rows[:6]) >= min(float(x["end"]) for x in rows[:6]):
                raise ValueError("Expected six overlapping requests")
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    keys = ("seconds", "cpuSeconds", "p95ms", "peakMiB", "controlledBytes")
    writer.writerow(["model", "run", *keys])
    for model in r10.REFERENCE:
        for r in (*results.RUNS, "median"):
            values = [median(runs[model, i][k] for i in results.RUNS) if r == "median"
                      else runs[model, r][k] for k in keys]
            writer.writerow([model, r, *(round(v, 5) for v in values)])
    path = dest / "six.csv"
    if write:
        path.write_bytes(buf.getvalue().encode())
    if path.read_bytes() != buf.getvalue().encode():
        raise ValueError("Six-core summary drift")
    print(buf.getvalue(), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--models", type=Path, default=Path("G:/embed-lab/models"))
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if args.source:
        run(args)
    verify(args.output, bool(args.source))
