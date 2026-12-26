"""Replay independent JevEmbed texts through Run and explicit RunBatch."""
import argparse
import base64
import csv
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "artifacts/r10"
DLL = HERE / "driver/bin/Release/net11.0/Driver.dll"
MODELS = ("jevembed-kalm-mini", "jevembed-qwen3-0.6b")


def run_series(tag, cases, sizes, rounds):
    sys.path.insert(0, str(HERE.parent / "round7"))
    import run7
    run7.select_inputs()
    run = run7.lab.run
    folder = OUT / tag
    folder.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="4")
    with ZipFile(HERE.parent / "round9/records.zip") as z:
        records = list(csv.DictReader(z.read("compare/quality-vectors.csv").decode().splitlines()))
    refs = {(x["model"], x["key"]): x for x in records if x["round"] == "0"}
    for r in range(rounds):
        for m, model in enumerate(MODELS):
            for j, mode in enumerate(cases):
                subset = run.read(model, mode, r)
                if tag == "screen":
                    subset = subset[:12 if mode == "doc" else 48]
                warm = [("warm", t) for _, t in run.read(model, "warm")[:2]]
                src = OUT / f"{tag}-{model}-{mode}-{r}.tsv"
                src.write_text("".join(k + "\t" + base64.b64encode(t.encode()).decode() + "\n"
                                       for k, t in warm + subset), encoding="utf8")
                offset = (m + r + j) % len(sizes)
                for size in sizes[offset:] + sizes[:offset]:
                    name = f"{model}-{mode}-b{size}-r{r}"
                    dst = folder / name
                    proc = subprocess.run(["dotnet", DLL, model, run.root / model / "model.safetensors", src,
                                           "4", str(size), dst, "55"], env=env, stdout=subprocess.PIPE, check=True)
                    (folder / (name + ".time")).write_bytes(proc.stdout)
                    data = Path(str(dst) + ".bin").read_bytes()
                    pos = 0
                    with Path(str(dst) + ".csv").open() as f:
                        rows = list(csv.DictReader(f))
                    hashes = []
                    for (key, text), x in zip(subset, rows, strict=True):
                        ref = refs[model, key]
                        end = pos + 4 * int(x["dim"])
                        digest = sha256(data[pos:end]).hexdigest()
                        expected = ref["refSha256" if model == MODELS[0] else "sha256"]
                        if (run.key(text) != key or key != x["key"] or x["tokens"] != ref["tokens"]
                                or x["dim"] != ref["dim"] or x["truncated"] != "False" or digest != expected):
                            raise ValueError((name, key, expected, digest))
                        hashes.append(digest)
                        pos = end
                    if len(data) != pos:
                        raise ValueError(name)
                    (folder / (name + ".sha256")).write_text("\n".join(hashes) + "\n", encoding="ascii")
                    latency = sorted(float(x["end"]) - float(x["submit"]) for x in rows)
                    print(name, "ms", proc.stdout.decode().splitlines()[1].split(",")[0],
                          "P95", round(latency[(len(rows) * 95 - 1) // 100], 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("series", choices=("screen", "docs", "queries"))
    args = parser.parse_args()
    if args.series == "screen":
        run_series("screen", ["query", "doc"], [1, 2, 4, 8], 1)
    elif args.series == "docs":
        run_series("docs", ["doc"], [1, 2], 3)
    else:
        run_series("queries", ["query"], [1, 2, 4, 8], 3)
