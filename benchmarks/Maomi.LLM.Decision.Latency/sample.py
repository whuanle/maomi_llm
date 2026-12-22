"""Draw a balanced ten-question plan, with the same order for all engines."""

import argparse
import json
import random
import secrets
from pathlib import Path

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--seed", type=int, default=secrets.randbits(32))
args = parser.parse_args()
rng = random.Random(args.seed)
pool = [
    json.loads(line) for line in (here / "pool.jsonl").read_text("utf8").splitlines()
]
warmup = json.loads((here / "questions.json").read_text("utf8"))["warmup"]

cases = []
zh_yes = rng.choice([2, 3])
for language, yes in [("zh", zh_yes), ("en", 5 - zh_yes)]:
    for truth, count in [(True, yes), (False, 5 - yes)]:
        group = [
            row for row in pool if row["language"] == language and row["truth"] == truth
        ]
        cases.extend(rng.sample(group, count))
rng.shuffle(cases)
orders = []
for _ in range(3):
    order = rng.sample(range(10), 10)
    while orders and order[0] == orders[-1][-1]:
        rng.shuffle(order)
    orders.append(order)

plan = dict(
    seed=args.seed, poolSize=len(pool), cases=cases, warmup=warmup, orders=orders
)
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2), "utf8")
print(f"Seed {args.seed}, saved to {args.output}")
