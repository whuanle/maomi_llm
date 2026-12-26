"""Validate the final local NuGet package against the selected per-model results."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
CASES = {"jevembed-kalm-mini": "base", "jevembed-qwen3-0.6b": "full"}


def collect(package):
    from run9 import old, OUT
    run = old.run
    run.lab = OUT
    run.out = OUT / "selected-results"
    run.out.mkdir(exist_ok=False)
    dest = OUT / "selected"
    copytree(OUT / "base", dest)
    with ZipFile(package) as z:
        dll = z.read("lib/net11.0/" + old.DLL)
    (dest / old.DLL).write_bytes(dll)
    checks = dict(package=run.digest(package), assembly=sha256(dll).hexdigest(), outputs=[])
    for model, ref in CASES.items():
        for mode in ("doc", "query"):
            run.execute(model, mode, "selected", 4, 8, 0, mask="55", flags=["packed"], tag="-check")
            stem = f"-{model}-{mode}-w4c8-r0"
            actual = OUT / ("selected" + stem + "-check")
            baseline = OUT / (ref + stem + "-compare")
            for ext in (".tsv", ".bin"):
                if run.digest(Path(str(actual) + ext)) != run.digest(Path(str(baseline) + ext)):
                    raise ValueError(f"Unexpected package output at {stem}{ext}")
            def metadata(prefix):
                with Path(str(prefix) + ".csv").open() as f:
                    return [(x["key"], x["tokens"], x["dim"], x["truncated"]) for x in csv.DictReader(f)]
            if metadata(actual) != metadata(baseline):
                raise ValueError(stem)
            checks["outputs"].append(dict(model=model, mode=mode, reference=ref, count=len(metadata(actual)),
                                          sha256=run.digest(Path(str(actual) + ".bin"))))
    (OUT / "selected.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf8")


def verify():
    with ZipFile(HERE / "records.zip") as archive:
        rows = list(csv.DictReader(archive.read("compare/quality-rounds.csv").decode().splitlines()))
    outputs = json.loads((HERE / "selected.json").read_bytes())["outputs"]
    expected = [dict(model=m, mode=x["mode"], reference=v, count=int(x["requests"]),
                     sha256=x["sha256" if v == "full" else "refSha256"])
                for m, v in CASES.items() for x in rows if x["model"] == m and x["round"] == "0"]
    if outputs != expected or sum(x["count"] for x in outputs) != 264:
        raise ValueError("Package verification mismatch")
    print("PASS 264 selected package vectors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path)
    args = parser.parse_args()
    if args.package:
        collect(args.package)
    else:
        verify()
