"""Summarize the four-round translation format and Q8_0 thread sweeps."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

FAMILIES = ("Hunyuan", "Plamo", "IndexTranslate")
FORMATS = ("BF16", "Q8_0", "Q4_K", "Q4_K_M")
LIMITS = (1, 2, 4, 6)


def summarize(records, scaling=False):
    seen = {}
    prompts = {}
    outputs = {}
    for row in records:
        model, sample, fmt = row["family"], row["id"], row["format"]
        variant = row["projectionThreads"] if scaling else fmt
        version = "scaling" if scaling else row["version"]
        key = model, version, sample, variant, row["round"]
        if key in seen:
            raise ValueError(f"Duplicate timing {key}")
        seen[key] = row
        if (row["generated"] != len(row["ids"]) or row["forced"] != (sample == "fixed")
                or (sample == "fixed" and row["generated"] != 16)
                or not 0 < row["peak"] <= row["permits"] == (6 if scaling else 4)
                or (scaling and fmt != "Q8_0")
                or not 0 < row["firstMs"] < row["ms"]
                or not math.isclose(row["ms"] - row["firstMs"], row["decodeMs"])):
            raise ValueError(f"Invalid timing {key}")
        if prompts.setdefault((model, sample), row["input"]) != row["input"]:
            raise ValueError(f"Inconsistent prompt size {key}")
        result = row["ids"], row["text"]
        if outputs.setdefault((model, sample, fmt), result) != result:
            raise ValueError(f"Output drift {key}")

    summaries = []
    for model in FAMILIES:
        for version in (("scaling",) if scaling else ("initial", "final")):
            for sample in (("fixed",) if scaling else ("short", "fixed")):
                baseline = None
                for variant in (LIMITS if scaling else FORMATS):
                    rows = [seen.pop((model, version, sample, variant, r)) for r in range(1, 5)]
                    ms, first, decode = (median(r[k] for r in rows) for k in ("ms", "firstMs", "decodeMs"))
                    if baseline is None:
                        baseline = ms
                    row = rows[0]
                    summary = dict(family=model, version=version, scenario=sample, format=row["format"],
                                   prompt=row["input"], generated=row["generated"], ms=round(ms, 3),
                                   first_ms=round(first, 3), decode_ms=round(decode, 3),
                                   decode_tokens_per_s=round(1000 * (row["generated"] - 1) / decode, 3))
                    if scaling:
                        summary.update(thread_limit=variant, speedup=round(baseline / ms, 4),
                                       efficiency_pct=round(100 * baseline / ms / variant, 2))
                    else:
                        summary.update(latency_drop_pct_vs_bf16=round(100 * (1 - ms / baseline), 2))
                    summaries.append(summary)
    if seen:
        raise ValueError(f"Unexpected timing {next(iter(seen))}")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--scaling", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig") as f:
        rows = summarize((json.loads(line) for line in f), args.scaling)
    with args.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
