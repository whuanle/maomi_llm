"""Isolate JevEmbed builds at the round 8 baseline and time public sessions."""
import argparse
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round8"))
import measure as old

OUT = old.OUT = old.ROOT / "artifacts/r9"
old.BASE = "d5ecd34"
CANDIDATE = "251974c"
PKG = old.PKG
VARIANTS = ("base", "full", "prof", "profnew", "trial", "fold", "inner", "shortblock")


def profile(path):
    source = path.read_text(encoding="utf8")
    def insert(anchor, code, after=False):
        nonlocal source
        assert source.count(anchor) == 1, anchor
        source = source.replace(anchor, anchor + code if after else code + anchor)
    insert("        for (int layer", """        Span<long> stamps = stackalloc long[11];
        long lastTick = System.Diagnostics.Stopwatch.GetTimestamp();
""")
    marks = ["            Linear(b+2", "            Linear(b+3", "            Linear(b+4", "            if (!s.IsQwen3) { Bias",
             "            if (n >= 32", "            JevEmbedMath.Heads(attention", "            Linear(b+5",
             "            Linear(b+6", "            Linear(b+7", "            Linear(b+8"]
    for i, anchor in enumerate(marks):
        insert(anchor, f"            Mark(stamps, {i}, ref lastTick);\n")
    insert("            if (layer < s.Layers-1)", """            Mark(stamps, 10, ref lastTick);
            if (ids.Length >= 32) Console.Error.WriteLine($"{ids.Length},{layer}," + string.Join(",", stamps.ToArray()));
            lastTick = System.Diagnostics.Stopwatch.GetTimestamp();
""")
    insert("        Norm(1,hidden", """        static void Mark(Span<long> a, int i, ref long start)
        {
            long t = System.Diagnostics.Stopwatch.GetTimestamp();
            a[i] = t - start;
            start = t;
        }
""")
    path.write_text(source, encoding="utf8")


def build(name):
    if name == "base":
        old.build("base", None)
        return
    tree = OUT / ("tree-" + name)
    dest = OUT / name
    shutil.copytree(OUT / "tree-base", tree, ignore=shutil.ignore_patterns("obj", "bin"))
    folder = tree / PKG
    if name.startswith("prof"):
        profile(folder / "JevEmbedModel.cs")
    if name in ("full", "profnew", "fold", "inner", "shortblock"):
        units = [PKG / "JevWideProjection.cs"]
        if name in ("full", "profnew"):
            units.append(PKG / "JevEmbedProjection.cs")
        archive = subprocess.check_output(["git", "archive", "--format=zip", CANDIDATE,
                                           *(p.as_posix() for p in units)], cwd=old.ROOT)
        with ZipFile(io.BytesIO(archive)) as z:
            z.extractall(tree)
    if name in ("fold", "inner", "shortblock"):
        subprocess.run(["git", "apply", "--unidiff-zero", "--directory=" + tree.relative_to(old.ROOT).as_posix(),
                        HERE / "fold.patch"], cwd=old.ROOT, check=True)
    if name in ("inner", "shortblock"):
        p = folder / "JevWideProjection.cs"
        text = p.read_text()
        col = "        for (int col = 0; col < count; col += 16)"
        k = "        for (int k = 0; k < width; k += Block)"
        if name == "inner":
            text = text.replace(col + "\n" + k, k + "\n" + col)
        else:
            text = text.replace("Block = 512", "Block = 256")
        p.write_text(text)
    if name == "trial":
        p = folder / "JevWideProjection.cs"
        p.write_text(p.read_text().replace("not (3072 or 4864)", "not (896 or 1024 or 2048 or 3072 or 4864)"))
        p = folder / "JevEmbedProjection.cs"
        p.write_text(p.read_text().replace(" && width >= 3072", ""))
    subprocess.run(["dotnet", "build", folder, "-f", "net11.0", *old.OPTIONS,
                    "--artifacts-path", OUT / ("obj-" + name), "-o", dest], check=True)
    for file in (OUT / "driver").iterdir():
        if file.is_file() and not file.name.startswith(PKG.name + "."):
            shutil.copy2(file, dest / file.name)
    record = json.loads((OUT / "base.json").read_bytes())
    for key in record:
        record[key] = old.run.digest(dest / old.DLL if key == "binary" else tree / key)
    (OUT / (name + ".json")).write_text(json.dumps(record, indent=2))


def sample(variants, size):
    src = old.run.lab
    old.run7.select_inputs()
    for item in ("doc-en.json", "warm-en.json", "query-en.json"):
        shutil.copyfile(src / item, OUT / item)
    run = old.run
    run.lab = OUT
    run.out = OUT / "screen"
    run.out.mkdir(exist_ok=True)
    for model in reversed(run.models[10:]):
        for v in variants:
            # The shared driver captures subprocess stderr. Preserve the per-layer
            # samples without changing its standard timing output or other runs.
            original = subprocess.run
            def capture(*args, **kw):
                res = original(*args, **kw)
                if v.startswith("prof"):
                    (OUT / f"{v}-{model}.csv").write_bytes(res.stderr)
                return res
            with patch.object(run, "subprocess", run=capture):
                run.execute(model, "doc", v, 4, 8, 0, n=size, mask="55", flags=["packed"], tag="-screen")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "sample", "measure"))
    parser.add_argument("variants", nargs="+", choices=VARIANTS)
    parser.add_argument("--size", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    os.environ["DOTNET_PROCESSOR_COUNT"] = "4"
    old.psutil.Process().cpu_affinity([0, 2, 4, 6])
    if args.action == "build":
        for name in args.variants:
            build(name)
    elif args.action == "sample":
        sample(args.variants, args.size)
    else:
        if args.variants != ["base", "full"]:
            parser.error("Use measure base full for the paired benchmark")
        old.measure("compare", args.variants, args.rounds, True)
