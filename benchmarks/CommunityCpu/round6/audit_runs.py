"""Check the same JIT settings in both revisions and retain all raw trial metrics."""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round5"))
from report import EMBED, LAB, REFERENCES, aggregate, comparisons, embedding, read_csv, save, startup

ROOT = LAB / "r6"
JIT = {"jit": "base", "jit-tiered": "base-tiered"}


def fingerprints():
    hashes = {}
    for platform in REFERENCES:
        for build in ("base", "jit", "base-aot", "aot", "half"):
            folder = ROOT / platform / build
            files = [folder / ("Embedding.Cpu.exe" if platform == "win" else "Embedding.Cpu")]
            if not build.endswith("aot"):
                files.extend([folder / "Embedding.Cpu.dll", *folder.glob("Maomi.*.dll")])
            hashes[platform, build] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
            if not build.endswith("aot"):
                hashes[platform, build + "-tiered"] = hashes[platform, build]
    for line in (HERE.parent / "round5/binaries.sha256").read_text().splitlines():
        digest, relative = line.split("  ", 1)
        platform, mode, name = relative.split("/")
        if mode in ("jit", "aot"):
            baseline = "base" if mode == "jit" else "base-aot"
            if hashes[platform, baseline].get(name) != digest:
                raise ValueError(f"Round 5 binary changed: {relative}")
    return hashes


def summarize(cases, hashes, directory, baselines, repeat=1):
    rows, checks = [], []
    # Check both JIT settings against one previous binary for output parity.
    # Performance comparisons use the matching old setting for each build.
    reference = next(iter(baselines.values()))
    for platform, workload, model in cases:
        group = f"{platform}/{workload}/{model}"
        folder = ROOT / platform / directory / workload / model
        for trial in range(6):
            base = folder / f"{reference}-{trial}"
            for engine in (*baselines.values(), *baselines, *REFERENCES[platform]):
                target = folder / f"{engine}-{trial}"
                if not (target / "done").is_file():
                    raise ValueError(f"Missing run in {target}")
                row = embedding(model, target, base, (group, engine, str(trial)), checks,
                                input_turn=trial % 3, workload=workload, repeat=repeat)
                startup(target, base, row, checks[-1], hashes, {})
                row["allocated_mib"] = None
                if engine not in REFERENCES[platform]:
                    counters, = read_csv(target / "run.log")
                    row["allocated_mib"] = int(counters["allocated"]) / 2**20
                rows.append(row)
    medians = aggregate(rows, turns="012345")
    pairs = list(comparisons(rows, medians, baselines))
    print(directory, len(rows), "processes,", sum(r["n"] for r in rows), "timed queries,",
          sum(r["bitwise_rows"] + r["first_bitwise"] for r in checks if r["engine"] in baselines),
          "bitwise matching candidate vectors")
    return {"rounds.csv": rows, "medians.csv": medians, "pairs.csv": pairs, "vectors.csv": checks}


if __name__ == "__main__":
    binaries = fingerprints()
    matrix = [(p, q, m) for p in REFERENCES for q in ("query1", "query4") for m in EMBED]
    half = [(p, q, "gte-small") for p in REFERENCES for q in ("query1", "query4")]
    sustained = [(p, "query4", "minilm-l6-v2") for p in REFERENCES]
    results = {
        "": summarize(matrix, binaries, "results", JIT),
        "native-": summarize(matrix, binaries, "native", {"aot": "base-aot"}),
        "half-": summarize(half, binaries, "half-results", {"half-tiered": "jit-tiered"}),
        "sustained-": summarize(sustained, binaries, "sustained", JIT, repeat=10),
    }
    for prefix, tables in results.items():
        for filename, records in tables.items():
            save(HERE / (prefix + filename), records)
    lines = [f"{digest}  {platform}/{build}/{name}\n" for (platform, build), files in sorted(binaries.items())
             if not build.endswith("-tiered") for name, digest in sorted(files.items())]
    (HERE / "binaries.sha256").write_text("".join(lines), encoding="utf8", newline="\n")
