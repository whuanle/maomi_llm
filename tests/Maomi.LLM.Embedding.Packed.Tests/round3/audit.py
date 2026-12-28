"""Verify local package DLLs, AOT inputs and six consumer runs; write audit artifacts."""
import csv
import hashlib
from pathlib import Path
import shutil
import sys
import zipfile

root = Path(sys.argv[1])
dest = Path(sys.argv[2])
dest.mkdir(parents=True, exist_ok=True)
version = (root / "version").read_text().strip()
rows = []
hashes = []


def check(expectation, label):
    if not expectation:
        raise ValueError(label)


def record(name, data):
    hashes.append(f"{hashlib.sha256(data).hexdigest()}  {name}")


for name in ["net8", "net9", "net10", "net11", "avx2", "portable"]:
    with (root / (name + ".csv")).open() as stream:
        result = list(csv.DictReader(stream))
    check(len(result) == len({(r["model"], r["format"], r["tokens"]) for r in result}) == 51, name)
    check({r["fp32Fma"] for r in result} == {str(name != "portable")}, name)
    peak = max(float(r["maxAbs"]) for r in result)
    cos = min(float(r["cos"]) for r in result)
    norm = max(abs(float(r["norm"]) - 1) for r in result)
    print(f"| {result[0]['runtime']} | {result[0]['mode']} | 51/51 | {peak:.6g} | {cos:.14f} | {norm:.5g} |")
    rows += result

suffix = "." + version + ".nupkg"
for package in sorted((root / "feed").glob("*" + suffix)):
    name = package.name.removesuffix(suffix)
    with zipfile.ZipFile(package) as archive:
        for major in [8, 9, 10, 11]:
            tf = f"net{major}.0"
            dll = name + ".dll"
            payload = archive.read(f"lib/{tf}/{dll}")
            paths = [root / "consumer/bin/Release" / tf, root / "build/bin" / name / ("release_" + tf)]
            if major == 11:
                paths.extend(root / (isa + "-build/bin/Consumer/release_net11.0_win-x64")
                             for isa in ["avx2", "portable"])
            for directory in paths:
                check((directory / dll).read_bytes() == payload, directory / dll)
            record(f"{name}/lib/{tf}/{dll}", payload)
    record(package.name, package.read_bytes())

for isa in ["avx2", "portable"]:
    record(isa + "/Consumer.exe", (root / isa / "Consumer.exe").read_bytes())
check(len(hashes) == 32, "Expected 6 packages, 24 DLLs, 2 AOT executables.")
(dest / "platform.sha256").write_text("\n".join(hashes) + "\n", encoding="utf8", newline="\n")
shutil.copyfile(root / "sources.sha256", dest / "sources.sha256")
with (dest / "platform.csv").open("w", encoding="utf8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
