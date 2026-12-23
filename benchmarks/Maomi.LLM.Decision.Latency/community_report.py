"""Validate and summarize paired warm CPU requests on the community-100 plan."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

BANDS = [(1, 89), (90, 110), (111, 192), (193, 320), (321, 511)]
DETAIL = [
    (90, 96),
    (97, 100),
    (101, 110),
    (193, 256),
    (257, 320),
    (321, 384),
    (385, 448),
    (449, 511),
]


def require_same_gguf(left, right):
    digest = left.get("sha256")
    if (
        left["file"] != right["file"]
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(char not in "0123456789abcdef" for char in digest)
        or digest != right.get("sha256")
    ):
        raise ValueError("Missing or mismatched GGUF identity. Rerun both measurements.")


def check_plan(plan):
    cases = {r["id"]: r for r in plan["cases"]}
    labels = Counter((r["source"], r["truth"]) for r in cases.values())
    if len(cases) != 100 or len(plan["cases"]) != 100 or not plan["orders"]:
        raise ValueError("Expected 100 unique IDs and at least one round.")
    if labels != Counter(
        {(s, b): 25 for s in ("JevBench", "BoolQ") for b in (True, False)}
    ):
        raise ValueError("Source or label imbalance.")
    for key in ("id", "question", "evidence"):
        values = [
            " ".join(r[key].casefold().split()) for r in plan["cases"] + plan["warmup"]
        ]
        if not all(values) or len(set(values)) != len(values):
            raise ValueError(f"Duplicate or empty {key}.")
    for low, high in BANDS:
        group = [
            r["truth"] for r in cases.values() if low <= r["tokens"]["jev"] <= high
        ]
        if len(group) != 20 or sum(group) != 10:
            raise ValueError(f"Invalid stratum {low}-{high}.")
    for order in plan["orders"]:
        if sorted(order) != list(range(100)):
            raise ValueError("Incomplete round.")
    return cases


def load(folder, engine, name, threads, plan, cases):
    file = folder / f"{engine}-{name}-{threads}-pinned.json"
    data = json.loads(file.read_text("utf8"))
    expected = [
        (plan["cases"][i]["id"], k)
        for k, order in enumerate(plan["orders"])
        for i in order
    ]
    rows = data["records"]
    if (
        data["name"] != name
        or data["threads"] != threads
        or [(r["id"], r["round"]) for r in rows] != expected
    ):
        raise ValueError(f"Wrong model, thread count or order in {file}")
    key = {"verdict-batch": "verdict", "verdict": "verdict", "watt": "watt"}.get(
        name, "jev"
    )
    if engine == "maomi" and key == "jev":
        for item, meta in zip(
            plan["warmup"] + plan["cases"], data["meta"], strict=True
        ):
            prompt = (
                f"<s><evidence>\n{item['evidence'].strip()}\n</evidence>\n\n"
                f"Question: {item['question'].strip()}\nAnswer:"
            )
            if meta["id"] != item["id"] or meta["prompt"] != prompt:
                raise ValueError(f"Prompt mismatch in {file} {item['id']}")
            if "tokens" in item and len(meta["tokens"]) != item["tokens"]["jev"]:
                raise ValueError(f"Tokenization mismatch in {file} {item['id']}")
    for r in rows:
        if not (0 < r["ms"] < math.inf and 0 <= r["prob"] <= 1):
            raise ValueError(f"Invalid measurement {file} {r['id']}")
        if r["count"] != cases[r["id"]]["tokens"][key] or (
            engine == "llama" and r["cache"] != 0
        ):
            raise ValueError(f"Length mismatch or cache hit in {file} {r['id']}")
    return data


def metrics(rows):
    times = sorted(r["ms"] for r in rows)
    return dict(
        p50=median(times),
        p95=times[math.ceil(len(times) * 0.95) - 1],
        ms_per_token=sum(times) / sum(r["count"] for r in rows),
    )


def add_case_results(table, engine, data):
    prefix = f"{engine}_{data['name']}"
    by_case = {key: [] for key in table}
    for row in data["records"]:
        by_case[row["id"]].append(row)
    for key, runs in by_case.items():
        table[key][f"{prefix}_ms"] = median(r["ms"] for r in runs)
        table[key][f"{prefix}_yes"] = runs[0]["prob"]


def compare(rows, refs, cases, low, high):
    a, b = [], []
    for r, other in zip(rows, refs, strict=True):
        if low <= cases[r["id"]]["tokens"]["jev"] <= high:
            a.append(r)
            b.append(other)
    ours, ref = metrics(a), metrics(b)
    first = [r for r in a if r["round"] == 0]
    mismatches = sorted(
        {
            r["id"]
            for r, t in zip(a, b, strict=True)
            if (r["prob"] >= 0.5) != (t["prob"] >= 0.5)
        }
    )
    return dict(
        band=f"{low}-{high}",
        questions=len(first),
        requests=len(a),
        time_share_pct=100 * sum(r["ms"] for r in a) / sum(r["ms"] for r in rows),
        maomi=ours,
        reference=ref,
        p50_gain_pct=100 * (1 - ours["p50"] / ref["p50"]),
        paired_median_gain_pct=median(
            100 * (1 - r["ms"] / t["ms"]) for r, t in zip(a, b, strict=True)
        ),
        paired_wins=sum(r["ms"] < t["ms"] for r, t in zip(a, b, strict=True)),
        correct=sum((r["prob"] >= 0.5) == cases[r["id"]]["truth"] for r in first),
        disagreements=mismatches,
        max_prob_delta=max(
            abs(r["prob"] - t["prob"]) for r, t in zip(a, b, strict=True)
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--cases-csv", type=Path)
    parser.add_argument("--threads", type=int, choices=[1, 4], default=4)
    args = parser.parse_args()
    plan = json.loads(args.questions.read_text("utf8"))
    cases = check_plan(plan)
    table = {
        key: dict(
            id=key,
            source=r["source"],
            domain=r["domain"],
            truth=r["truth"],
            **r["tokens"],
        )
        for key, r in cases.items()
    }
    for name in ("v4", "v5", "q4", "verdict", "watt"):
        data = load(args.results, "maomi", name, args.threads, plan, cases)
        rows = data["records"]
        add_case_results(table, "maomi", data)
        first = {r["id"]: r["prob"] for r in rows if r["round"] == 0}
        if any(r["prob"] != first[r["id"]] for r in rows):
            raise ValueError(f"Maomi probability drift across rounds for {name}")
        engine = "torch" if name in ("verdict", "watt") else "llama"
        for ref_name in ("verdict", "verdict-batch") if name == "verdict" else (name,):
            ref = load(args.results, engine, ref_name, args.threads, plan, cases)
            if engine == "llama":
                require_same_gguf(data, ref)
            add_case_results(table, engine, ref)
            groups = [
                compare(rows, ref["records"], cases, lo, hi)
                for lo, hi in [(1, 511), *BANDS, *DETAIL]
            ]
            summary = dict(
                model=name,
                reference=f"{engine}-{ref_name}",
                threads=args.threads,
                cpu_ms=data["cpuMs"] / len(rows),
                mean_busy_cores=data["cpuMs"] / sum(r["ms"] for r in rows),
                correct_by_source={
                    source: sum(
                        (first[key] >= 0.5) == item["truth"]
                        for key, item in cases.items()
                        if item["source"] == source
                    )
                    for source in ("JevBench", "BoolQ")
                },
                allocated_bytes=data["allocatedBytes"] / len(rows),
                peak_mib=data["peakBytes"] / 2**20,
                groups=groups,
            )
            print(json.dumps(summary))
    if args.cases_csv:
        with args.cases_csv.open("w", newline="", encoding="utf8") as file:
            writer = csv.DictWriter(file, fieldnames=next(iter(table.values())).keys())
            writer.writeheader()
            writer.writerows(sorted(table.values(), key=lambda row: row["jev"]))


if __name__ == "__main__":
    main()
