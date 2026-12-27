"""Join both counterbalanced series, or verify their checked-in results."""
import argparse
import csv
from pathlib import Path

from measure import HERE, summarize, write


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def validate(rows):
    pairs = {}
    for row in rows:
        key = row["series"], row["model"], row["workload"], row["turn"]
        versions = pairs.setdefault(key, {})
        if row["version"] in versions or not float(row["max_abs"]) < 1e-5:
            raise ValueError(row)
        versions[row["version"]] = row
    for key, versions in pairs.items():
        if len(versions) != (3 if key[2] == "query1" else 2):
            raise ValueError(key)
        if versions["base"]["sha256"] != versions["new"]["sha256"]:
            raise ValueError(key)
    if len(pairs) != 72 or sum(int(v["new"]["count"]) for v in pairs.values()) != 5976:
        raise ValueError("Incomplete matrix")


parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path, help="Directory containing formal/ and replay/")
parser.add_argument("--output", type=Path, default=HERE)
args = parser.parse_args()
if args.source:
    rows = [dict(series=series, **row) for series in ("formal", "replay")
            for row in read(args.source / series / "rounds.csv")]
    validate(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "rounds.csv", rows)
    write(args.output / "medians.csv", summarize(rows))
else:
    rows = read(args.output / "rounds.csv")
    validate(rows)
    expected = [{k: str(v) for k, v in row.items()} for row in summarize(rows)]
    if expected != read(args.output / "medians.csv"):
        raise ValueError("Medians differ")
    print("Verified 72 paired samples and 5,976 matching output vectors.")
