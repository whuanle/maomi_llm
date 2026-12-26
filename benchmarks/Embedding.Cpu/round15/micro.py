"""Summarize the 262-row, one-thread pack and projection probe."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from compare import HERE, r10, r14
from first import builds

SHAPES = [(896, 4864), (4864, 896), (1024, 3072), (3072, 1024)]
REPEATS = 16


def collect(work, folder):
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        libs = {}
        for v in ("base", "new"):
            libs[v] = sha256((work / v / r14.DLL).read_bytes()).hexdigest()
            for i in range(REPEATS):
                path = work / f"bench-{v}-{i}.csv"
                z.writestr(ZipInfo(path.name), path.read_bytes(), compress_type=ZIP_DEFLATED)
        z.writestr(ZipInfo("libs.json"), json.dumps(libs))
    (folder / "micro.zip").write_bytes(buf.getvalue())


def verify(folder):
    apps = builds(folder)
    with ZipFile(folder / "micro.zip") as z:
        if json.loads(z.read("libs.json")) != {v: x[r14.DLL] for v, x in apps.items()} or z.testzip():
            raise ValueError("Bad probe assemblies")
        all_rows, digests = {}, {}
        for v in ("base", "new"):
            rows = all_rows[v] = []
            for i in range(REPEATS):
                run = r10.rows(z.read(f"bench-{v}-{i}.csv"))
                if len(run) != 12:
                    raise ValueError("Incomplete process")
                for j, row in enumerate(run):
                    shape = int(row["width"]), int(row["columns"])
                    h = row["packed_sha256"], row["output_sha256"]
                    if (shape != SHAPES[j // 3] or int(row["rows"]) != 262 or int(row["iteration"]) != j % 3 + 1
                            or not all(r14.valid_digest(x.lower()) for x in h) or digests.setdefault(shape, h) != h
                            or not all(0 < float(row[k]) < 10000 for k in ("pack_ms", "project_ms"))):
                        raise ValueError(row)
                    rows.append(row)
    for w, c in SHAPES:
        for field in ("pack_ms", "project_ms"):
            a, b = (median(float(x[field]) for x in rows if int(x["width"]) == w) for rows in all_rows.values())
            print(f"{w}x{c} {field} {a:.4f} -> {b:.4f} ({100*(b/a-1):+.2f}%)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", type=Path)
    p.add_argument("--output", type=Path, default=HERE)
    args = p.parse_args()
    if args.collect:
        collect(args.collect, args.output)
    verify(args.output)
