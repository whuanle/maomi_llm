"""Estimate how limiting trace length changes the opportunity for exact reservation."""

import json
import random
from statistics import median

from verify import GOLD, N, SEEDS, replay, select


def compare(lengths):
    result = []
    for exact in (False, True):
        _, windows = replay(lengths, exact=exact)
        result.append(sum(w["steps"] for w in windows))
    return result


def main():
    gold = {
        r["id"]: (r["output"]["inputTokens"], len(r["output"]["ids"]))
        for r in json.loads(GOLD.read_bytes())["results"]
        if r["status"] == "ok"
    }
    for seed in SEEDS:
        lengths = [
            gold[json.loads(line)["id"]] for line in select(seed)[0].splitlines()
        ]
        print(
            seed,
            "fixed/exact steps at 14 and",
            N,
            compare(lengths[:14]),
            compare(lengths),
        )
    traces = [
        random.Random(seed).sample(list(gold.values()), 40)
        for seed in range(SEEDS[0], SEEDS[0] + 1000)
    ]
    print("length, fewer, equal, more, median saved steps, total steps change (%)")
    for n in (14, N, 40):
        pairs = [compare(trace[:n]) for trace in traces]
        saved = [a - b for a, b in pairs]
        print(
            n,
            sum(x > 0 for x in saved),
            saved.count(0),
            sum(x < 0 for x in saved),
            median(saved),
            round(-100 * sum(saved) / sum(a for a, _ in pairs), 2),
        )


if __name__ == "__main__":
    main()
