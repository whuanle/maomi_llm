"""Compare two Release Embedding.Cpu builds with Candidate=true on Windows."""
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys

old, new, lab, out = map(Path, sys.argv[1:5])
mask = sys.argv[5] if len(sys.argv) > 5 else "1000"
out.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="1")
variants = [("old", old), ("index", new)]

with (out / "wordpiece.csv").open("w", newline="", encoding="utf8") as metrics:
    writer = csv.writer(metrics, lineterminator="\n")
    writer.writerow("experiment,model,mode,round,variant,count,ms,loadMs,firstMs,steadyMiB,vectorSha256,metadataSha256".split(","))
    for model in ("gte-small", "minilm-l6-v2", "bge-small-en-v1.5"):
        weights = lab / "models" / model / "model.safetensors"
        for mode, n in (("query", 24), ("doc", 3)):
            for i in range(4):
                key = f"{model}-{mode}"
                lines = (lab / f"base-{key}-w4c8-r{i % 3}.tsv").read_text().splitlines()
                warm = [s for s in lines if s.startswith("warm\t")][:6]
                samples = [s for s in lines if not s.startswith("warm\t")][:n]
                if len(warm) != 6 or len(samples) != n:
                    raise ValueError(f"Incomplete corpus for {key}")
                data = out / f"{key}-{i}.tsv"
                data.write_text("\n".join(warm + samples) + "\n")
                checks = set()
                for version, root in variants[::1 if i % 2 == 0 else -1]:
                    prefix = out / f"{key}-{i}-{version}"
                    run = subprocess.run(
                        ["dotnet", root / "Embedding.Cpu.dll", model, weights, data,
                         "1", "1", prefix, mask, "packed"],
                        check=True, stdout=subprocess.PIPE, text=True, env=env)
                    stats = next(csv.DictReader(run.stdout.splitlines()))
                    vectors = hashlib.sha256(Path(f"{prefix}.bin").read_bytes()).hexdigest()
                    with Path(f"{prefix}.csv").open() as f:
                        meta = [(x["key"], x["tokens"], x["truncated"]) for x in csv.DictReader(f)]
                    if len(meta) != n:
                        raise ValueError(f"Missing result for {prefix}")
                    digest = hashlib.sha256(str(meta).encode()).hexdigest()
                    checks.add((vectors, digest))
                    writer.writerow(["wordpiece", model, mode, i, version, n,
                                     stats["ms"], stats["loadMs"], stats["first"],
                                     stats["steady"], vectors, digest])
                if len(checks) != 1:
                    raise ValueError(f"Output mismatch for {key}, round {i}")
