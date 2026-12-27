"""Audit every startup vector and timed inference before summarizing six paired trials."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "platforms"))
from audit import EMBED, LAB, aggregate, embedding, read_csv, save

ROOT = LAB / "r5"
MODES = ("jit", "hybrid", "aot")
REFERENCES = {"win": ("ort", "ov"), "linux": ("ort",)}
METRICS = ("rate", "p95_ms", "cpu_ms", "peak_MiB", "model_ms", "engine_ms", "launch_ms")


def first_output(folder):
    timing, = read_csv(folder / "output.startup.csv")
    meta = int(timing["tokens"]), timing["truncated"].lower(), int(timing["dim"])
    vector = np.fromfile(folder / "output.first.bin", "<f4")
    if vector.size != meta[2] or not np.isfinite(vector).all() or not np.any(vector):
        raise ValueError(f"Invalid first vector in {folder}")
    return timing, meta, vector


def startup(folder, base, row, check, hashes, archived):
    timing, meta, vector = first_output(folder)
    _, expected, reference = first_output(base)
    error = float(np.max(np.abs(vector.astype("d") - reference)))
    exact = vector.tobytes() == reference.tobytes()
    if meta != expected or error >= 1e-5 or (not exact and row["engine"] not in ("ort", "ov")):
        raise ValueError(f"First inference differs in {folder}: {error}")
    check.update(first_bitwise=int(exact), first_max_abs=f"{error:.12g}")

    receipt = json.loads((folder / "command.json").read_bytes())
    platform = row["workload"].split("/")[0]
    mode = row["engine"]
    if receipt.get("tiered", False) != mode.endswith("-tiered"):
        raise ValueError(f"Unexpected tiered compilation setting in {folder}")
    if mode not in REFERENCES[platform]:
        for name, digest in hashes[platform, mode].items():
            # Original runs predate per-process hashes. Use their independently
            # verified archive manifest, never the current binary as its own proof.
            recorded = (receipt["sha256"].get(name) if "sha256" in receipt
                        else archived.get(f"{platform}/{mode}/{name}"))
            if recorded != digest:
                raise ValueError(f"Binary mismatch for {name} in {folder}")
    launch = (int(timing["firstUtcTicks"]) - receipt["launch_ticks"]) / 10000
    setup = float(timing["setupMs"])
    sessions = float(timing["sessionsMs"]) if timing["sessionsMs"] else None
    if (sessions is None) != (row["engine"] in ("ort", "ov")):
        raise ValueError(f"Missing or duplicate session timing in {folder}")
    if float(timing["loadMs"]) != row["load_ms"] or float(timing["first"]) != row["first_ms"]:
        raise ValueError(f"Inconsistent timing in {folder}")
    model = row["load_ms"] + (sessions or 0) + row["first_ms"]
    engine = setup + model
    if not 0 < engine <= launch < math.inf:
        raise ValueError(f"Invalid launch interval in {folder}")
    row.update(setup_ms=setup, sessions_ms=sessions, model_ms=model, engine_ms=engine, launch_ms=launch)


def comparisons(rows, medians, baselines=None):
    if baselines is None:
        baselines = {mode: "base" for mode in MODES}
    for current in medians:
        mode = current["engine"]
        if mode not in baselines:
            continue
        group = current["workload"]
        versions = {r["engine"]: r for r in medians if r["workload"] == group}
        refs = REFERENCES[group.split("/")[0]]
        trials = {(r["engine"], r["turn"]): r["rate"] for r in rows if r["workload"] == group}
        wins = sum(trials[mode, t] > max(trials[ref, t] for ref in refs) for t in "012345")
        pair = dict(workload=group, engine=mode, rate_wins=wins)
        for metric in METRICS:
            choose = max if metric == "rate" else min
            best = choose(refs, key=lambda name: versions[name][metric])
            pair[metric + "_ref"] = best
            pair[metric + "_vs_best"] = current[metric] / versions[best][metric]
            pair[metric + "_vs_base"] = current[metric] / versions[baselines[mode]][metric]
        yield pair


def fingerprints():
    hashes = {}
    for platform in REFERENCES:
        for mode in ("base", *MODES):
            hashes[platform, mode] = {}
            folder = ROOT / platform / mode
            app = folder / ("Embedding.Cpu.exe" if platform == "win" else "Embedding.Cpu")
            files = [app]
            if mode != "aot":
                files.extend([folder / "Embedding.Cpu.dll", *folder.glob("Maomi.*.dll")])
            for file in files:
                with file.open("rb") as stream:
                    hashes[platform, mode][file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def summarize(cases, hashes, archived, directory="results", repeat=1):
    rows, checks = [], []
    for platform, workload, model in cases:
        group = f"{platform}/{workload}/{model}"
        folder = ROOT / platform / directory / workload / model
        for trial in range(6):
            base = folder / f"base-{trial}"
            for engine in ("base", *MODES, *REFERENCES[platform]):
                target = folder / f"{engine}-{trial}"
                if not (target / "done").is_file():
                    raise ValueError(f"Missing run in {target}")
                row = embedding(model, target, base, (group, engine, str(trial)), checks,
                                input_turn=trial % 3, workload=workload, repeat=repeat)
                startup(target, base, row, checks[-1], hashes, archived)
                rows.append(row)
    medians = aggregate(rows, turns="012345")
    pairs = list(comparisons(rows, medians))
    print(len(rows), "processes,", sum(r["n"] for r in rows), "timed queries,",
          sum(c["bitwise_rows"] + c["first_bitwise"] for c in checks if c["engine"] in MODES),
          "bitwise matching candidate vectors")
    return {"rounds.csv": rows, "medians.csv": medians, "pairs.csv": pairs, "vectors.csv": checks}


if __name__ == "__main__":
    binaries = fingerprints()
    manifest = HERE / "binaries.sha256"
    archive = {}
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            checksum, path = line.split("  ", 1)
            archive[path] = checksum
    main_cases = [(platform, workload, model) for platform in REFERENCES
                  for workload in ("query1", "query4") for model in EMBED]
    main_tables = summarize(main_cases, binaries, archive)
    sustained = [(platform, workload, "minilm-l6-v2") for platform, workload in
                 (("linux", "query4"), ("win", "query1"), ("win", "query4"))]
    sustained_tables = summarize(sustained, binaries, archive, "sustained", repeat=10)
    for prefix, tables in (("", main_tables), ("sustained-", sustained_tables)):
        for filename, records in tables.items():
            save(HERE / (prefix + filename), records)
    lines = [f"{digest}  {platform}/{mode}/{name}\n" for (platform, mode), files in sorted(binaries.items())
             for name, digest in sorted(files.items())]
    manifest.write_text("".join(lines), encoding="utf8", newline="\n")
