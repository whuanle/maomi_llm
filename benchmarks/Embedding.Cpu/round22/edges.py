"""Compare direct inference across short-workspace boundaries and fallback inputs."""
import argparse
import base64
import csv
import os
from pathlib import Path
import subprocess
import sys

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import models, root

# Include sentinels, combining marks, expanding Hangul decomposition, astral
# characters and genuine truncations. Interleave short and long admissions.
TEXTS = [
    "", "?", "[MASK] user [SEP] account", "<mask> query: <s>", "Cafe\u0301",
    "\uac01" * 85, "\U0001f30d location", "query: " + "?" * 118,
    "passage: " + "." * 116, "!" * 520, "after truncation",
]
for size in (93, 94, 95, 124, 125, 126, 127, 128):
    TEXTS.extend(["?" * size, "\u4e2d" * size, "abc"])


def run(folder, version, name, mask):
    target = folder / name
    command = ["dotnet", version / "Embedding.Cpu.dll", name, root / name / "model.safetensors",
               folder / "input.tsv", "1", "1", target, mask, "packed", "strict"]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, env=dict(
        os.environ, DOTNET_ReadyToRun="0", DOTNET_TieredCompilation="0"))
    with Path(str(target) + ".csv").open() as file:
        rows = [(row["key"], row["tokens"], row["truncated"], row["dim"])
                for row in csv.DictReader(file)]
    data = Path(str(target) + ".bin").read_bytes()
    if len(rows) != len(TEXTS) or len(data) != 4 * sum(int(row[3]) for row in rows):
        raise ValueError(f"Incomplete output for {name}")
    return rows, data


def main():
    parser = argparse.ArgumentParser()
    for name in ("base", "new", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mask", default="500")
    parser.add_argument("--extended", action="store_true", help="Cover medium BERT plans and Latin/CJK normalization.")
    args = parser.parse_args()
    if args.extended:
        for size in (94, 95, 126, 127, 189, 190, 191, 192, 193, 253, 254, 255, 256):
            TEXTS.extend(["\u0130" * size, "\u300a" * size, "\uff01" * size, "!" * size])
        TEXTS.extend(["".join(map(chr, range(0x80, 0x180))), "\u00b7\u00c9\u016b\u300b\uff60",
                      "\uac01" * 126, "\uac01" * 254, "after fallback"])
    mask = int(args.mask, 16)
    psutil.Process().cpu_affinity([i for i in range(mask.bit_length()) if mask & (1 << i)])
    folders = [args.output / kind for kind in ("base", "new")]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "input.tsv").open("w", encoding="ascii") as file:
            for key, text in [("warm", "warmup"), *enumerate(TEXTS)]:
                print(key, base64.b64encode(text.encode()).decode(), sep="\t", file=file)
    for name in models[:6]:
        original = run(folders[0], args.base, name, args.mask)
        candidate = run(folders[1], args.new, name, args.mask)
        if original != candidate:
            raise ValueError(f"Output metadata or bytes changed for {name}")
        print(f"{name}: {len(TEXTS)} identical outputs", flush=True)


if __name__ == "__main__":
    main()
