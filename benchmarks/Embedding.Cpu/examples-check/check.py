"""Read the replay outputs and both published example datasets. Writes only to stdout."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(path.read_bytes())


def require(value, message):
    if not value:
        raise ValueError(message)


def embedding(rows, archived, beta):
    require(len(rows) == len(archived) == 12 * 4 * 20 * 8, "Unexpected row count")
    print("TSV rows differing from Dec 22 JSON scores:", sum(a != b for a, b in zip(rows, archived)))
    by_query = defaultdict(dict)
    docs = beta["docs"]
    passages = {(d["id"], lang):d[lang] for d in docs for lang in ("en", "zh")}
    for r in rows:
        key = (r["模型"], r["问题语言"], r["文档语言"], r["问题"], r["预期ID"])
        scores = by_query[key]
        value = float(r["余弦相似度"])
        require(math.isfinite(value) and r["候选ID"] not in scores, f"Invalid score row {key}")
        require(r["原文"] == passages[r["候选ID"], r["文档语言"]], f"Beta text changed {key}")
        scores[r["候选ID"]] = value
    require(len(by_query) == 960 and all(len(g) == 8 for g in by_query.values()), "Bad groups")
    print("model,direction,strict_first_20,top_ties,beta_hits,changed_scores,max_score_delta,changed_orders")
    for name, model in beta["models"].items():
        for qlang, dlang in (("zh", "zh"), ("en", "en"), ("zh", "en"), ("en", "zh")):
            direction = f"{qlang}-{dlang}"
            recorded = [r["scores"][dlang] for r in model["results"] if r["lang"] == qlang]
            require(len(recorded) == 20, f"Missing beta rows {name} {direction}")
            hits = ties = order_diff = 0
            deltas = []
            for query, old in zip(beta["queries"], recorded, strict=True):
                expected = query["expected"]
                scores = by_query[name, qlang, dlang, query[qlang], expected]
                now = [scores[d["id"]] for d in docs]
                hits += scores[expected] > max(x for id_, x in scores.items() if id_ != expected)
                ties += now.count(max(now)) > 1
                deltas.extend(abs(x-y) for x,y in zip(now, old, strict=True))
                order_diff += sorted(range(8), key=now.__getitem__) != sorted(range(8), key=old.__getitem__)
            print(name, direction, hits, ties, model["hits"][direction], sum(d > 0 for d in deltas),
                  max(deltas), order_diff, sep=",")
    require(rows == archived, "At least one Dec 22 score, ID, text, or field changed")


def search(current, archived, beta):
    data = read_json(current)
    print("Search JSON byte-identical to Dec 22:", current.read_bytes() == archived.read_bytes())
    require(len(data["Docs"]) == 8 and len(data["Cases"]) == 23, "Unexpected hybrid corpus")
    require(data["Docs"] == beta["docs"], "Hybrid documents changed")
    changes = 0
    for r, old in zip(data["Cases"], beta["cases"], strict=True):
        changes += (r["Text"] != old["text"] or r["Expected"] != old.get("expected") or
                    r["Tokens"] != old["tokens"] or r["CodeFirst"] != old["codeFirstIds"] or
                    any(r[m] != old["results"][m.lower()] for m in ("BM25","BGE","RRF")))
    print("Hybrid cases differing from beta, excluding timings:", changes)
    print("method,first_20,top3_20,outside_returned_3")
    for method in ("BM25", "BGE", "RRF", "CodeFirst"):
        first = top3 = outside = 0
        for case in data["Cases"]:
            ids = case[method] if method == "CodeFirst" else [x["Id"] for x in case[method]]
            if case["Expected"] is None:
                outside += bool(ids)
            else:
                first += case["Expected"] in ids[:1]
                top3 += case["Expected"] in ids[:3]
        print(method, first, top3, outside, sep=",")
    require(current.read_bytes() == archived.read_bytes(), "Hybrid output changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lab", type=Path)
    parser.add_argument("docs", type=Path)
    args = parser.parse_args()
    zh, en = (args.docs / lang / "maomi_runtime/data" for lang in ("zh", "en"))
    scores = args.lab / "embedding-scores.tsv"
    hybrid = args.lab / "search-results.json"
    reference = zh / "embedding-search-20261222.json"
    target = zh / "search-zh-20261222.json"
    for file in (scores, hybrid, reference, target, zh / "embedding-beta3.json", zh / "search-zh-beta3.json"):
        print(sha256(file.read_bytes()).hexdigest(), file.name)
    for name in ("embedding-beta3.json", "search-zh-beta3.json"):
        require(read_json(zh / name) == read_json(en / name), f"Beta datasets disagree: {name}")
    with scores.open(encoding="utf-8-sig", newline="") as f:
        embedding(list(csv.DictReader(f, delimiter="\t")), read_json(reference)["scores"],
                  read_json(zh / "embedding-beta3.json"))
    search(hybrid, target, read_json(zh / "search-zh-beta3.json"))
