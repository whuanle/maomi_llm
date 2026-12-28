"""Place the shortest and longest FLORES warm-up examples first for independent launches."""
from pathlib import Path
import json
import sys

source, output = map(Path, sys.argv[1:])
warm = "warmup.en-zh.jsonl"
dev = "dev.en-zh.jsonl"
rows = (source / warm).read_bytes().splitlines()
for group, choose in (("short", min), ("long", max)):
    dest = output / group
    dest.mkdir(exist_ok=True, parents=True)
    first = choose(rows, key=lambda row: json.loads(row)["refTokens"])
    print(group, json.loads(first)["id"])
    reordered = [first] + [row for row in rows if row != first]
    (dest / warm).write_bytes(b"\n".join(reordered) + b"\n")
    (dest / dev).write_bytes((source / dev).read_bytes())
