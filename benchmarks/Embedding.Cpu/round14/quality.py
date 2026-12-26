"""Evaluate 39 English MLQA dev questions against the fixed 32 JevEmbed passages.

--prepare WORK writes private query inputs. --collect WORK --output REPORT reads
the driver's little-endian Float32 .bin files and matching .csv metadata (NumPy).
Pairs encode query then index. O = base, N = new, M = old on even zero-based
document rows and new on odd ones. Sort descending, breaking ties by input order.
Each query has exactly one gold document. Compare overlaps and drops to OO.
--verify REPORT recomputes rankings from archived cosine scores without the lab.
"""
import argparse
import base64
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
MODELS = ("jevembed-kalm-mini", "jevembed-qwen3-0.6b")
DEV_SHA = "85e0b48afa438f2938b6d74f3896133c87cb5f96e68d5280c5a36f67a6c56ab1"
# Ordered document and query hashes including the full positive mapping.
LABEL_SHA = "af20a532d36a67d36c2753c5b2ec8ea7011d19d945abcdd5998c5c2946990caa"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_labels(labels):
    if digest(json.dumps(labels, separators=(",", ":")).encode()) != LABEL_SHA:
        raise ValueError("MLQA labels or order changed")


def reference():
    with ZipFile(HERE.parent / "round9/records.zip") as z:
        rows = list(csv.DictReader(z.read("compare/quality-vectors.csv").decode().splitlines()))
    return {m: [r for r in rows if r["model"] == m and r["round"] == "0" and r["mode"] == "doc"]
            for m in MODELS}


def prepare(work):
    sys.path.insert(0, str(HERE.parent))
    import run

    dev = (run.lab / "MLQA_V1/dev/dev-context-en-question-en.json").read_bytes()
    if digest(dev) != DEV_SHA:
        raise ValueError("MLQA dev release mismatch")
    gold = defaultdict(set)
    for page in json.loads(dev)["data"]:
        for para in page["paragraphs"]:
            for qa in para["qas"]:
                gold[qa["question"]].add(run.key(para["context"]))

    ref = reference()
    docs = [x["key"] for x in ref[MODELS[0]]]
    # Keep every positive. All matching questions in this split have just one.
    queries = {}
    for doc in docs:
        matches = sorted((q for q in gold if doc in gold[q]), key=run.key)
        if not 1 <= len(matches) <= 2 or any(gold[q] != {doc} for q in matches):
            raise ValueError(f"Incomplete or ambiguous labels for {doc}")
        for q in matches:
            queries[run.key(q)] = (q, doc)
    labels = {"docs": docs, "gold": {k: d for k, (_, d) in queries.items()}}
    check_labels(labels)
    if len(set(docs)) != 32 or len(queries) != 39:
        raise ValueError("Unexpected MLQA sample")
    work.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        passages = run.read(model, "doc", 0)
        if ([k for k, _ in passages] != docs or [r["key"] for r in ref[model]] != docs
                or any(run.key(t) != k for k, t in passages)):
            raise ValueError(f"Round 9 document order mismatch for {model}")
        warm = run.read(model, "warm")[:2]
        if len(warm) != 2 or any(k in queries or run.key(t) != k for k, t in warm):
            raise ValueError("Invalid warmup queries")
        data = [("warm", t) for _, t in warm] + [(k, t) for k, (t, _) in queries.items()]
        payload = "".join(k + "\t" + base64.b64encode(t.encode()).decode() + "\n" for k, t in data)
        (work / f"{model}-retrieval.tsv").write_text(payload, encoding="ascii")
    (work / "labels.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="ascii")
    print(f"Prepared {len(docs)} passages, {len(queries)} queries and two warmups per model")


def vectors(work, model, suffix, keys, dim, tokens):
    import numpy as np

    arrays, hashes = {}, {}
    for version in ("base", "new"):
        name = f"{model}-{suffix}"
        folder = work / version
        with (folder / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        counts = [int(r["tokens"]) for r in rows]
        if tokens is None:
            tokens = counts
        if ([r["key"] for r in rows] != keys or counts != tokens or min(counts) <= 0
                or any(int(r["dim"]) != dim or r["truncated"] != "False" for r in rows)):
            raise ValueError(f"{version}/{name}: unexpected IDs, dimensions, tokens or truncation")
        data = (folder / f"{name}.bin").read_bytes()
        hashes[version] = digest(data)
        arrays[version] = np.frombuffer(data, dtype="<f4").reshape(len(keys), dim)

    a, b = arrays.values()
    same = (a.view("<u4") == b.view("<u4")).all(axis=1)
    error = np.abs(a.astype("d") - b).max(axis=1)
    normalized, deviations = [], []
    for arr in (a, b):
        x = arr.astype("d")
        norms = np.linalg.norm(x, axis=1)
        if not np.isfinite(x).all() or max(abs(norms - 1)) > 1e-4:
            raise ValueError(f"{name}: invalid unit vectors")
        normalized.append(x / norms[:, None])
        deviations.append(abs(norms - 1))
    cos = np.sum(normalized[0] * normalized[1], axis=1).clip(-1, 1)
    details = dict(hashes=hashes, tokens=tokens, byteExact=same.tolist(), cosine=cos.tolist(),
                   maxAbs=error.tolist(), baseNormError=deviations[0].tolist(), newNormError=deviations[1].tolist())
    return normalized, details


def collect(work, output):
    labels = json.loads((work / "labels.json").read_bytes())
    check_labels(labels)
    ref = reference()
    output.mkdir(parents=True, exist_ok=True)
    archive = io.BytesIO()
    with ZipFile(archive, "w") as z:
        z.writestr(ZipInfo("labels.json"), json.dumps(labels), compress_type=ZIP_DEFLATED)
        for model in MODELS:
            if [x["key"] for x in ref[model]] != labels["docs"]:
                raise ValueError("Reference mismatch")
            dim = int(ref[model][0]["dim"])
            docs, doc_info = vectors(work, model, "doc-b1-r0", labels["docs"], dim,
                                     [int(r["tokens"]) for r in ref[model]])
            queries, query_info = vectors(work, model, "retrieval", list(labels["gold"]), dim, None)
            launch = {}
            for version in ("base", "new"):
                metadata = json.loads((work / version / f"{model}-retrieval.json").read_bytes())
                if metadata != json.loads((work / version / f"{model}-doc-b1-r0.json").read_bytes()):
                    raise ValueError("Retrieval driver or CPU settings differ from timing")
                launch[version] = metadata
            info = dict(doc=doc_info, query=query_info, launch=launch)
            z.writestr(ZipInfo(model + ".json"), json.dumps(info, allow_nan=False), compress_type=ZIP_DEFLATED)
            # Storing the four pairwise score matrices also allows mixed-index replay.
            for q, query in zip("ON", queries):
                for d, corpus in zip("ON", docs):
                    scores = (query @ corpus.T).astype("<f8").tobytes()
                    z.writestr(ZipInfo(f"{model}-{q}{d}.f64"), scores, compress_type=ZIP_DEFLATED)
    (output / "quality.zip").write_bytes(archive.getvalue())
    for name, content in reports(output).items():
        (output / name).write_text(content, encoding="ascii", newline="")
    verify(output)


def numeric(info, keys):
    for field, values in info.items():
        if field != "hashes" and (len(values) != len(keys) or not all(map(math.isfinite, values))):
            raise ValueError(field)
    exact = sum(info["byteExact"])
    hashes = info["hashes"]
    if (hashes["base"] == hashes["new"]) != (exact == len(keys)):
        raise ValueError("Digest mismatch")
    deviation = max(info["baseNormError"] + info["newNormError"])
    if deviation > 1e-4 or min(info["tokens"]) <= 0:
        raise ValueError("Invalid vector metadata")
    cos = info["cosine"]
    return dict(n=len(keys), byteExact=exact, minCos=min(cos), minCosKey=keys[cos.index(min(cos))],
                maxAbs=max(info["maxAbs"]), maxNormError=deviation, maxTokens=max(info["tokens"]),
                sha256=hashes)


def evaluate(labels, scores, model):
    docs = labels["docs"]
    gold = labels["gold"]
    rows, changes = [], []
    for pair in ("OO", "NO", "ON", "NN", "OM", "NM"):
        hits = {k: 0 for k in (1, 5, 10)}
        common = dict.fromkeys(hits, 0)
        reciprocal = discounted = full = 0.0
        changed = 0
        for i, (key, positive) in enumerate(gold.items()):
            old = scores["OO"][i]
            if pair[1] == "M":
                # Zero-based even rows stay old, odd rows are replaced.
                sim = [scores[pair[0] + "ON"[j % 2]][i][j] for j in range(len(docs))]
            else:
                sim = scores[pair][i]
            baseline = sorted(range(len(docs)), key=old.__getitem__, reverse=True)
            ranking = sorted(range(len(docs)), key=sim.__getitem__, reverse=True)
            pos = docs.index(positive)
            rank = ranking.index(pos) + 1
            for k in hits:
                hits[k] += rank <= k
                common[k] += len(set(ranking[:k]).intersection(baseline[:k]))
            full += 1 / rank
            if rank <= 10:
                reciprocal += 1 / rank
                discounted += 1 / math.log2(rank + 1)
            if baseline[0] != ranking[0]:
                changed += 1
                changes.append(dict(pair=pair, key=key, gold=positive, old=docs[baseline[0]], new=docs[ranking[0]],
                                    oldRank=baseline.index(pos) + 1, rank=rank,
                                    oldMargin=old[baseline[0]] - old[baseline[1]],
                                    margin=sim[ranking[0]] - sim[ranking[1]]))
        n = len(gold)
        row = dict(model=model, pair=pair, n=n, docs=len(docs),
                   **{f"r{k}": hits[k] / n for k in hits},
                   mrr10=reciprocal / n, ndcg10=discounted / n, mrr=full / n,
                   **{f"overlap{k}": common[k] / (k * n) for k in common}, top1Changes=changed)
        rows.append(row)
        row["maxDrop"] = max(0.0, *(rows[0][k] - row[k] for k in ("r1", "r5", "r10", "mrr10", "ndcg10")))
        row["retrievalPass"] = row["maxDrop"] <= .0100000001
    return rows, changes


def reports(folder):
    summary, detail = [], {}
    with ZipFile(folder / "quality.zip") as z:
        labels = json.loads(z.read("labels.json"))
        check_labels(labels)
        for model in MODELS:
            info = json.loads(z.read(model + ".json"))
            doc = numeric(info["doc"], labels["docs"])
            query = numeric(info["query"], list(labels["gold"]))
            scores = {}
            for pair in ("OO", "NO", "ON", "NN"):
                data = z.read(f"{model}-{pair}.f64")
                matrix = list(struct.iter_unpack("<32d", data))
                if len(matrix) != len(labels["gold"]) or any(not abs(x) <= 1.00000001 for row in matrix for x in row):
                    raise ValueError(f"Invalid scores for {model}-{pair}")
                scores[pair] = matrix
            for i, exact in enumerate(info["query"]["byteExact"]):
                if exact and any(scores["O" + d][i] != scores["N" + d][i] for d in "ON"):
                    raise ValueError("Identical queries produced different scores")
            rows, flips = evaluate(labels, scores, model)
            summary.extend(rows)
            detail[model] = dict(doc=doc, query=query, top1Changes=flips)
    csv_text = io.StringIO()
    writer = csv.DictWriter(csv_text, fieldnames=summary[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary)
    return {"quality.json": json.dumps(detail, indent=2, allow_nan=False) + "\n", "summary.csv": csv_text.getvalue()}


def verify(folder):
    for name, expected in reports(folder).items():
        if (folder / name).read_text(encoding="ascii") != expected:
            raise ValueError(f"Offline replay differs from {name}")
    print("Verified 2 models × 39 queries × 6 combinations against 32 documents")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", type=Path)
    mode.add_argument("--collect", type=Path)
    mode.add_argument("--verify", type=Path, nargs="?", const=HERE / "retrieval")
    parser.add_argument("--output", type=Path, default=HERE / "retrieval")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare)
    elif args.collect:
        collect(args.collect, args.output)
    else:
        verify(args.verify)


if __name__ == "__main__":
    main()
