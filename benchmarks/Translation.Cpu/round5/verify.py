"""Recompute every published Linux timing row and verify the Windows holdout."""
from collections import defaultdict
import csv
import json
from statistics import median
import sys

from quality import ROOT, BENCH, MODELS, DATA, baseline
sys.path.insert(0, str(BENCH / "round4"))
from documents import verify as verify_documents
from round4.verify import check, lengths
from score import audit

AMD = ROOT / "amd"
VERSIONS = ("r4final", "r5oldpool", "r5pool", "r5final")


def checked(model, folder, clients, sessions, cycle, variants, config=None):
    split = "dev" if folder == "main" else "tune"
    count = 100 if split == "dev" else 40
    stem = f"{model}.en-zh.{split}{count}.b1.c{clients}.w{sessions}.r{cycle}"
    native = "pilot" if folder == "ct2" else folder
    paths = [AMD / native / f"{stem}.{v}.json" for v in variants]
    family = model.split("-")[0]
    if config:
        size, inter, intra = config
        file = f"{family}.float32.{split}.en-zh.{count}.batch{size}.w{inter}x{intra}.c8.r{cycle}.json"
        paths.append(AMD / folder / split / file)
    for row in check(paths, split, cycle, clients, sessions, AMD, folder, config):
        stats = json.loads((AMD / row["file"]).read_bytes())["summary"]
        if row["model"] != family:
            raise ValueError(row["file"])
        if row["version"] == "ct2":
            row.update(layout="batch", batch=stats["batchSize"], intra=stats["intra"])
        else:
            shared = row["version"] in ("r5oldpool", "r5pool", "r5combined", "r5assist", "r5final")
            if stats["layout"] != ("pool" if shared else "default"):
                raise ValueError(row["file"])
            row.update(layout=stats["layout"], batch="", intra="")
        if folder != "ct2" or row["version"] == "ct2":
            yield row


def timings():
    for model in MODELS:
        for cycle in range(3):
            yield from checked(model, "main", 8, 8, cycle, VERSIONS, (8, 1, 4))
        for clients, sessions, rounds in [(8, 4, 3), (1, 1, 1), (32, 8, 1)]:
            for cycle in range(rounds):
                yield from checked(model, "scale", clients, sessions, cycle, ["r4final", "r5final"])
        variants = ["r4final", "r5oldpool", "r5pool", "r5combined", "r5assist"]
        if model != "marian-f32":
            variants.extend(["r5reduce", "r5coop", "r5wait"])
        yield from checked(model, "pilot", 8, 8, 0, variants)
        for config in [(4, 2, 2), (4, 1, 4), (8, 1, 4)]:
            yield from checked(model, "ct2", 8, 8, 0, ["r4final"], config)


def holdout():
    for model in MODELS:
        for pair in (["en-zh"] if model == "marian-f32" else ["en-zh", "zh-en"]):
            path = ROOT / "quality" / f"{model}.{pair}.devtest.r5final.json"
            meta = json.loads(path.read_bytes())["summary"]
            timed = AMD / "main" / f"{model}.en-zh.dev100.b1.c8.w8.r0.r5final.json"
            identity = json.loads(timed.read_bytes())["summary"]
            if (meta["count"] != 1012 or meta["remainingBudget"] or
                    any(meta[k] != identity[k] for k in ("runner", "assembly", "workers", "adapter", "layout"))):
                raise ValueError(path)
            scores = audit(DATA / f"devtest.{pair}.jsonl", [baseline(model, pair), path], 0)
            changed = scores["comparisons"][0]
            if changed["mismatches"] or changed["differences"].get("unavailable_ids"):
                raise ValueError((path, changed["mismatches"][:1]))
            (path.parent / f"{model}.{pair}.audit.json").write_text(
                json.dumps(scores, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
            score = scores["scores"][1]
            print(model, pair, score["success"], score["bleu"], score["chrf"])


def verify_matrices():
    reference = None
    for cycle in range(3):
        for version in ("r4final", "r5reduce"):
            data = json.loads((ROOT / "matrices" / f"{version}.{cycle}.json").read_bytes())
            digests = {(r["tensor"], r["rows"]): r["sha256"] for r in data}
            if len(digests) != 8 or (reference and reference != digests):
                raise ValueError((version, cycle))
            reference = digests


if __name__ == "__main__":
    weights = json.loads((AMD / "weights.json").read_bytes())
    hashes = {r["Hash"] for r in json.loads((BENCH / "encoder/weights.json").read_bytes())}
    if set(weights) != set(MODELS) or not set(weights.values()) <= hashes:
        raise ValueError("Unexpected weights")
    verify_matrices()
    verify_documents(AMD / "documents", ("r4final", "r5final"))
    rows = list(timings())
    for filename, records in [("rounds.csv", rows), ("lengths.csv", lengths(rows, AMD, "main"))]:
        with (ROOT / filename).open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    print(len(rows), "reports", sum(r["success"] for r in rows), "translations")
    groups = defaultdict(list)
    for row in rows:
        if row["series"] in ("main", "scale"):
            key = (row["series"], row["model"], row["clients"], row["workers"], row["version"])
            groups[key].append(row)
    for key, group in groups.items():
        print(*key, *(round(median(x[k] for x in group), 3)
                      for k in ("rate", "p95", "cpuMsPerSentence", "peakMiB")))
    holdout()
