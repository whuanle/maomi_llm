"""Build a balanced, length-stratified decision workload from pinned public data."""

import argparse
import hashlib
import json
import random
import subprocess
import urllib.request
from pathlib import Path

import pyarrow.parquet as parquet
from tokenizers import Tokenizer

JEV = "JevBench/jevbench/resolve/cfd3325a6ff0752cda83f799c507ce81c4d0c58d/data/questions.jsonl"
BOOL = "google/boolq/resolve/35b264d03638db9f4ce671b711558bf7ff0f80d5/data/validation-00000-of-00001.parquet"
# Inclusive bounds, JevBench and BoolQ quotas PER LABEL. Sample scarce cells first.
STRATA = [
    (449, 511, 3, 0),
    (385, 448, 3, 0),
    (321, 384, 4, 0),
    (257, 320, 4, 1),
    (193, 256, 4, 1),
    (151, 192, 4, 1),
    (111, 150, 3, 2),
    (101, 110, 0, 3),
    (97, 100, 0, 4),
    (90, 96, 0, 3),
    (65, 89, 0, 3),
    (49, 64, 0, 3),
    (1, 48, 0, 4),
]


def download(folder, source, digest):
    path = folder / Path(source).name
    if path.exists():
        content = path.read_bytes()
    else:
        with urllib.request.urlopen(
            "https://huggingface.co/datasets/" + source, timeout=90
        ) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Unexpected data in {path}")
    if not path.exists():
        path.write_bytes(content)
    return path


def candidates(folder):
    jev = download(
        folder, JEV, "0b5efe958d2f9a0e5e6a0291def23f6bbd6494d2a41b894cfebffcad0246aa41"
    )
    boolq = download(
        folder, BOOL, "52355d11524b4b874a9b9dcc278feb10f672d52c4f4eff9872e695ede59820f8"
    )
    for line in jev.read_text("utf8").splitlines():
        r = json.loads(line)
        if r["type"] == "noul" and r["gold"] in ("true", "false"):
            yield dict(
                id=f"jev-{r['case_id']}-{r['question_key']}",
                source="JevBench",
                domain=r["domain"],
                evidence=r["state"],
                question=r["instructions"],
                truth=r["gold"] == "true",
            )
    for index, r in enumerate(parquet.read_table(boolq).to_pylist()):
        yield dict(
            id=f"boolq-{index}",
            source="BoolQ",
            domain="Wikipedia",
            evidence=r["passage"],
            question=r["question"],
            truth=r["answer"],
        )


def encoder_lengths(v, w, row):
    state, question = row["evidence"], row["question"]
    if (
        state.lstrip().startswith("{")
        or len(v.encode(state, add_special_tokens=False).ids) > 504
    ):
        return None
    texts = [
        "query: " + state,
        "passage: " + question + " No",
        "passage: " + question + " Yes",
    ]
    verdict = [len(v.encode(t).ids) for t in texts]
    parts = [state, "choice question: " + question, " No", " Yes"]
    watt = [
        len(w.encode(t.replace("<mask>", " "), add_special_tokens=False).ids)
        for t in parts
    ]
    packed = sum(watt) + 5
    if max(verdict) > 512 or watt[1] > 256 or max(watt[2:]) > 64 or packed > 8192:
        return None
    return {"verdict": sum(verdict), "watt": packed}


def sample(pool, lengths, weights, rng):
    v = Tokenizer.from_file(str(weights / "verdict-small/tokenizer.json"))
    w = Tokenizer.from_file(str(weights / "watt-flash-0.1/tokenizer/tokenizer.json"))
    for tokenizer in (v, w):
        tokenizer.no_truncation()
        tokenizer.no_padding()
    selected = []
    seen_questions, seen_states = set(), set()

    def pick(lo, hi, source, label, n):
        group = [
            r
            for r in pool
            if r["source"] == source
            and r["truth"] == label
            and lo <= (lengths[r["id"]] or 0) <= hi
        ]
        rng.shuffle(group)
        for row in group:
            question, state = [
                " ".join(row[k].casefold().split()) for k in ("question", "evidence")
            ]
            if question in seen_questions or state in seen_states:
                continue
            counts = encoder_lengths(v, w, row)
            if counts is None:
                continue
            seen_questions.add(question)
            seen_states.add(state)
            selected.append(
                dict(row, language="en", tokens=dict(jev=lengths[row["id"]], **counts))
            )
            n -= 1
            if n == 0:
                return
        raise ValueError(f"Insufficient distinct cases for {source} {label} {lo}-{hi}")

    for lo, hi, jev, boolq in STRATA:
        for source, n in (("JevBench", jev), ("BoolQ", boolq)):
            if n:
                for label in (False, True):
                    pick(lo, hi, source, label, n)
    rng.shuffle(selected)
    pick(280, 380, "BoolQ", True, 1)
    return selected[:-1], selected[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dll", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    rng = random.Random(args.seed)
    folder = args.output
    folder.mkdir(exist_ok=True, parents=True)
    pool = list(candidates(folder))
    path = folder / "pool.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in pool), "utf8")
    lengths = json.loads(
        subprocess.check_output(
            ["dotnet", args.dll, "lengths", "0", path, args.weights]
        )
    )
    cases, extra = sample(pool, lengths, args.weights, rng)
    warmup = json.loads(Path(__file__).with_name("questions.json").read_text("utf8"))[
        "warmup"
    ] + [extra]
    orders = []
    for _ in range(args.rounds):
        order = rng.sample(range(len(cases)), len(cases))
        while orders and order[0] == orders[-1][-1]:
            rng.shuffle(order)
        orders.append(order)
    plan = dict(
        seed=args.seed, poolSize=len(pool), cases=cases, warmup=warmup, orders=orders
    )
    payload = json.dumps(plan, ensure_ascii=False, indent=2).encode("utf8")
    (folder / "community-100.json").write_bytes(payload)
    print(len(cases), "questions, SHA256", hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
