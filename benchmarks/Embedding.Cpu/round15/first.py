"""One session, three short warmups, then the same 262-token document four times."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from compare import HERE, r10, r11, r14, reference


def builds(folder):
    with ZipFile(folder / "records.zip") as z:
        return {v: json.loads(z.read(name + ".json"))["sha256"] for *_, v, name in r14.schedule()}


def jobs(folder):
    ref, hashes = reference()
    with ZipFile(folder / "records.zip") as z:
        for i in r11.RUNS:
            for j, model in enumerate(r10.REFERENCE):
                pos, = [p for p, x in enumerate(ref[model, "doc", 0]) if x["tokens"] == "262"]
                for v in r11.VERSIONS[::(-1 if (i + j) % 2 else 1)]:
                    name = r10.prefix(v, model, "doc", 1, 0)
                    yield dict(model=model, tag=v, run=i, digest=hashes[name][pos],
                               key=ref[model, "doc", 0][pos]["key"],
                               app=json.loads(z.read(name + ".json"))["sha256"])


def run(args):
    reports = []
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for info in jobs(args.output):
            model, v = info["model"], info["tag"]
            driver = args.work / "app" / v / "Driver.dll"
            if r14.app_hashes(driver) != info["app"]:
                raise ValueError(driver)
            inputs = args.source / f"{model}-doc-0.tsv"
            lines = inputs.read_bytes().splitlines()
            pos = r14.input_keys(inputs).index(info["key"])
            if sha256(b"\n".join(lines[:2])).hexdigest() != "bcc47efac808b43a65b17cd6ae9f1991b275b871744a67be6e4239b37ace28c7":
                raise ValueError("Warmup mismatch")
            src = tmp / "single.tsv"
            src.write_bytes(b"\n".join(lines[:2] + [lines[pos + 2]] * 4) + b"\n")
            timing, = r10.rows(subprocess.check_output(
                ["dotnet", driver, model, args.models / model / "model.safetensors", src, "1", "1", tmp / "single", "55"],
                env=dict(os.environ, **r14.ENV, MAOMI_BENCH_JEV_INT8="1")))
            rows = r10.rows((tmp / "single.csv").read_bytes())
            size = 4 * r10.REFERENCE[model][1]
            raw = (tmp / "single.bin").read_bytes()
            if len(raw) != size * 4 or len(rows) != 4 or any(
                    x["key"] != info["key"] or x["tokens"] != "262" or
                    x["truncated"] != "False" or int(x["dim"]) * 4 != size or
                    sha256(raw[j*size:(j+1)*size]).hexdigest() != info["digest"] for j, x in enumerate(rows)):
                raise ValueError("First document drift")
            ms = [round(float(x["end"]) - float(x["start"]), 5) for x in rows]
            reports.append(dict(**info, ms=ms, loadMs=float(timing["loadMs"]), warmMs=float(timing["warmMs"])))
            print(info["run"], model, v, ms, flush=True)
    (args.output / "first.json").write_bytes((json.dumps(reports, indent=2) + "\n").encode())


def verify(folder):
    reports = json.loads((folder / "first.json").read_bytes())
    for info, x in zip(jobs(folder), reports, strict=True):
        if (any(x[k] != v for k, v in info.items()) or len(x["ms"]) != 4 or
                not all(math.isfinite(y) and y > 0 for y in x["ms"] + [x["loadMs"], x["warmMs"]])):
            raise ValueError(x)
    for model in r10.REFERENCE:
        for v in r11.VERSIONS:
            runs = [x for x in reports if (x["model"], x["tag"]) == (model, v)]
            print(model, v, "first / hot / load + warm + first (ms)",
                  median(x["ms"][0] for x in runs), median(median(x["ms"][1:]) for x in runs),
                  median(x["loadMs"] + x["warmMs"] + x["ms"][0] for x in runs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true")
    p.add_argument("--source", type=Path, default=r14.WORK / "inputs")
    p.add_argument("--models", type=Path, default=Path("G:/embed-lab/models"))
    p.add_argument("--work", type=Path, default=r14.ROOT / "artifacts/r15/measure")
    p.add_argument("--output", type=Path, default=HERE)
    args = p.parse_args()
    if args.run:
        run(args)
    verify(args.output)
