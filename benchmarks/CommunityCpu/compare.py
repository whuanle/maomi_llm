"""Compare each deployment profile with the fastest measured reference at the same concurrency."""
from collections import defaultdict

from summarize import HERE, read_csv, save


def match(workload, entries):
    if workload == "raw":
        yield "accept", [e for e in entries if e != "accept"]
    elif workload == "yolo":
        yield "managed", ["ort"]
    elif workload in ("rec", "det"):
        for engine in ("stock", "jit", "maomi"):
            if engine in entries:
                yield engine, [e for e in entries if e in ("ov", "ort", "paddle")]
    elif "/" in workload:
        yield "maomi", [e for e in entries if e in ("ort", "ov", "torch")]
    else:
        yield "maomi", ["ct2"]
        for engine in ("batch2", "pool"):
            if engine in entries:
                yield engine, ["ct2repeat"]


def calculate(folder=HERE):
    groups = defaultdict(dict)
    for row in read_csv(folder / "medians.csv"):
        groups[row["workload"]][row["engine"]] = row
    rates = {(r["workload"], r["engine"], r["turn"]): float(r["rate"])
             for r in read_csv(folder / "rounds.csv")}
    for workload, entries in groups.items():
        for engine, options in match(workload, entries):
            other = max(options, key=lambda e: float(entries[e]["rate"]))
            own, ref = entries[engine], entries[other]
            if own["n"] != ref["n"]:
                raise ValueError(workload)
            wins = sum(rates[workload, engine, turn] > rates[workload, other, turn] for turn in "012")
            row = dict(workload=workload, maomi=engine, reference=other,
                       throughput_ratio=float(own["rate"])/float(ref["rate"]), faster_rounds=wins)
            for key in ("rate", "p50_ms", "p95_ms", "cpu_ms", "peak_MiB"):
                row[f"maomi_{key}"] = float(own[key])
                row[f"ref_{key}"] = float(ref[key])
            yield row


if __name__ == "__main__":
    save("pairs.csv", list(calculate()))
