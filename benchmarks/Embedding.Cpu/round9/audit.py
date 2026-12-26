"""Collect three paired JevEmbed runs or verify the archived results with the standard library.

python -B benchmarks/Embedding.Cpu/round9/audit.py --collect artifacts/r9 --output artifacts/r9-archive
python -B benchmarks/Embedding.Cpu/round9/audit.py
"""
import argparse
import math
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round8"))
import results  # noqa: E402

ROUNDS = 3
VERSIONS = ["base", "full"]
PAIRS = {"newQ/oldD", "oldQ/newD", "newQ/newD", "newQ/mixed", "oldQ/mixed"}


def paired(folder):
    timings = results.rows((folder / "rounds.csv").read_bytes())
    by_run = {(x["model"], x["run"], x["mode"], x["version"]): x for x in timings}
    with ZipFile(folder / "records.zip") as archive:
        quality = results.rows(archive.read("compare/quality-rounds.csv"))
        ranks = results.rows(archive.read("compare/quality-rank.csv"))
    for x in quality:
        model, r, mode = x["model"], x["round"], x["mode"]
        base, full = [by_run[model, r, mode, version] for version in VERSIONS]
        checks = [y for y in ranks if (y["model"], y["round"]) == (model, r)]
        if (len(checks) != len(PAIRS) or {y["pair"] for y in checks} != PAIRS
                or any(int(y["queries"]) != 100 or int(y["exact10"]) != 100 for y in checks)
                or int(x["requests"]) != (32 if mode == "doc" else 100)
                or not all(math.isfinite(float(x[key])) for key in ("minCos", "maxAbs", "maxNormErr"))):
            raise ValueError(f"Incomplete quality records for {model}/{r}/{mode}")

        def delta(metric):
            return round(100 * (float(full[metric]) / float(base[metric]) - 1), 2)

        yield dict(model=model, run=r, mode=mode,
                   baseSeconds=base["seconds"], fullSeconds=full["seconds"], timePct=delta("seconds"),
                   baseP95ms=base["p95ms"], fullP95ms=full["p95ms"], p95Pct=delta("p95ms"),
                   requests=x["requests"], exactVectors=x["exactVectors"], minCos=x["minCos"],
                   maxAbs=x["maxAbs"], maxNormErr=x["maxNormErr"])


def verify(folder, write):
    # Reuse the timing, precision and ordered top-ten checks from round 8.
    results.verify(folder, write)
    rows = list(paired(folder))
    if len({(x["model"], x["run"], x["mode"]) for x in rows}) != len(results.MODELS) * ROUNDS * 2:
        raise ValueError("Missing or duplicate paired runs")
    path = folder / "paired.csv"
    data = results.encode(rows)
    if write:
        path.write_bytes(data)
    elif path.read_bytes() != data:
        raise ValueError("Summary drift: paired.csv")
    summary = results.rows((folder / "summary.csv").read_bytes())
    for model in results.MODELS:
        group = [x for x in rows if x["model"] == model]
        print(model)
        for mode in ("doc", "query"):
            base, full = [x for x in summary if x["model"] == model and x["mode"] == mode]
            print(f"  {mode} {base['seconds']} -> {full['seconds']} s ({full['timePct']}%), "
                  f"P95 {base['p95ms']} -> {full['p95ms']} ms ({full['p95Pct']}%)")
        print(f"  exact vectors {sum(int(x['exactVectors']) for x in group)}/"
              f"{sum(int(x['requests']) for x in group)}, "
              f"min cosine {min(float(x['minCos']) for x in group):.16g}, "
              f"max abs {max(float(x['maxAbs']) for x in group):.9g}, "
              f"ordered top-10 unchanged for {ROUNDS} rounds x {len(PAIRS)} pairs x 100 queries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, help="Measurement root with compare/ and raw vectors")
    parser.add_argument("--output", type=Path, help="New archive directory or existing directory to verify")
    args = parser.parse_args()
    results.RUNS = {"compare": (ROUNDS, VERSIONS)}
    if args.collect:
        if not args.output:
            parser.error("--collect requires --output")
        # The shared collector archives every file under compare/. Keep raw inputs and vectors outside it.
        for path in (args.collect / "compare").iterdir():
            if path.suffix not in (".csv", ".time"):
                raise ValueError(f"Unexpected file in timing directory: {path}")
        results.collect(args.collect, args.output, history=None)
    verify(args.output or HERE, bool(args.collect))
