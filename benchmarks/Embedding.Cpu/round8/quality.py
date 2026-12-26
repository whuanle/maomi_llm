"""Audit saved JevEmbed w4c8 vectors without loading models or running inference.

python quality.py --measurements artifacts/r8/compare --output artifacts/r8/quality

R3 denotes the frozen new-* archive, separate from a measured version called r3.
Rates are fractions. exactVectors counts whole byte-identical float32 rows.
Rank counts are per query against the reference's own query/document ranking.
"""

import argparse
import base64
import csv
from hashlib import sha256
import os
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
import numpy as np  # noqa: E402

MODELS = {"jevembed-kalm-mini": 896, "jevembed-qwen3-0.6b": 1024}
SIZES = {"doc": (32, 7654), "query": (100, 1270)}


def read_vectors(folder, stem, mode, dim, compare=None):
    # round7 copies only the request log and timing to compare/.
    log = (folder / (stem + ".csv")).read_bytes()
    if compare and (compare / (stem + ".csv")).read_bytes() != log:
        raise ValueError(f"{stem}: request logs differ")
    rows = list(csv.DictReader(log.decode("utf-8-sig").splitlines()))
    keys = [(x["key"], int(x["tokens"])) for x in rows]
    if (
        (len(keys), sum(n for _, n in keys)) != SIZES[mode]
        or len({key for key, _ in keys}) != len(rows)
        or any(int(x["dim"]) != dim or x["truncated"] != "False" for x in rows)
    ):
        raise ValueError(f"{stem}: invalid requests, tokens, dimensions or truncation")

    tsv = (folder / (stem + ".tsv")).read_bytes()
    inputs = [line.split(b"\t") for line in tsv.splitlines()]
    # prepare.key hashes the original UTF-8 text with a fixed prefix.
    if [k.decode() for k, _ in inputs] != ["warm", "warm", *(k for k, _ in keys)]:
        raise ValueError(f"{stem}: input key order differs from request log")
    for k, v in inputs[2:]:
        text = base64.b64decode(v, validate=True)
        if sha256(b"1226:" + text).hexdigest() != k.decode():
            raise ValueError(f"{stem}: input text does not match key")

    raw = (folder / (stem + ".bin")).read_bytes()
    a = np.frombuffer(raw, dtype="<f4").reshape(len(keys), dim)
    norms = np.linalg.norm(a.astype(float), axis=1)
    if not np.isfinite(a).all() or np.max(abs(norms - 1)) >= 1e-5:
        raise ValueError(f"{stem}: non-finite or non-unit vector")
    return (keys, sha256(tsv).hexdigest()), a


def vector_stats(info, keys, ref, current, vectors):
    left, right = ref.astype(float), current.astype(float)
    old_norm = np.linalg.norm(left, axis=1)
    norm = np.linalg.norm(right, axis=1)
    cosine = ((left / old_norm[:, None]) * (right / norm[:, None])).sum(1)
    error = np.max(abs(left - right), axis=1)
    equal = ref.view("u1") == current.view("u1")
    exact = equal.all(1)
    for i, (key, tokens) in enumerate(keys):
        vectors.append(
            dict(
                **info,
                key=key,
                tokens=tokens,
                dim=current.shape[1],
                refNorm=old_norm[i],
                norm=norm[i],
                cosine=cosine[i],
                maxAbs=error[i],
                byteExact=int(exact[i]),
                byteMatchRate=equal[i].mean(),
                refSha256=sha256(ref[i]).hexdigest(),
                sha256=sha256(current[i]).hexdigest(),
            )
        )
    return dict(
        **info,
        requests=len(keys),
        tokens=sum(n for _, n in keys),
        dim=current.shape[1],
        minNorm=norm.min(),
        maxNorm=norm.max(),
        maxNormErr=abs(norm - 1).max(),
        minCos=cosine.min(),
        maxAbs=error.max(),
        exactVectors=int(exact.sum()),
        exactVectorRate=exact.mean(),
        byteMatchRate=equal.mean(),
        refSha256=sha256(ref).hexdigest(),
        sha256=sha256(current).hexdigest(),
    )


def rank(query, docs):
    # Same normalized float64 scores and stable tie breaking as round4/audit.py.
    def unit(a):
        v = a.astype(float)
        return v / np.linalg.norm(v, axis=1)[:, None]

    return np.argsort(-(unit(query) @ unit(docs).T), axis=1, kind="stable")[:, :10]


def rankings(info, reference, current):
    old_q, old_d = reference["query"], reference["doc"]
    q, d = current["query"], current["doc"]
    before = rank(old_q, old_d)
    mixed = old_d.copy()
    mixed[::2] = d[::2]
    for pair, queries, docs in [
        ("newQ/oldD", q, old_d),
        ("oldQ/newD", old_q, d),
        ("newQ/newD", q, d),
        ("newQ/mixed", q, mixed),
        ("oldQ/mixed", old_q, mixed),
    ]:
        after = rank(queries, docs)
        same = before == after
        sets = np.sort(before, axis=1) == np.sort(after, axis=1)
        yield dict(
            **info,
            pair=pair,
            queries=len(q),
            exact1=int(same[:, 0].sum()),
            exact5=int(same[:, :5].all(1).sum()),
            exact10=int(same.all(1).sum()),
            set10=int(sets.all(1).sum()),
        )


def analyze(args):
    vectors, rounds, ranks = [], [], []
    history = args.history is not None
    refs = ["base", "R3"] if history else ["base"]
    for model, dim in MODELS.items():
        for r in range(args.rounds):
            matrices = {v: {} for v in [*args.versions, *refs]}
            keys = {}
            for mode in SIZES:
                stem = f"-{model}-{mode}-w4c8-r{r}"
                if history:
                    expected, matrices["R3"][mode] = read_vectors(
                        args.history, "new" + stem, mode, dim
                    )
                else:
                    expected, _ = read_vectors(args.measurements.parent,
                        "base" + stem + "-" + args.measurements.name, mode, dim)
                keys[mode] = expected[0]
                for v in args.versions:
                    actual, matrices[v][mode] = read_vectors(
                        args.measurements.parent,
                        v + stem + "-" + args.measurements.name,
                        mode,
                        dim,
                        args.measurements,
                    )
                    if actual != expected:
                        raise ValueError(f"{v}{stem}: inputs or tokens differ from reference")
            if "full" in matrices and "r3" in matrices:
                for mode in SIZES:
                    if matrices["full"][mode].tobytes() != matrices["r3"][mode].tobytes():
                        raise ValueError(f"Measured R3 differs from full: {model}/{mode}/{r}")
            for v in args.versions:
                for ref in refs:
                    if v == ref:
                        continue
                    info = dict(model=model, round=r, version=v, reference=ref)
                    for mode in SIZES:
                        rounds.append(
                            vector_stats(
                                dict(**info, mode=mode),
                                keys[mode],
                                matrices[ref][mode],
                                matrices[v][mode],
                                vectors,
                            )
                        )
                    ranks.extend(rankings(info, matrices[ref], matrices[v]))

    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in [("vectors", vectors), ("rounds", rounds), ("rank", ranks)]:
        path = args.output / f"quality-{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"{path} ({len(rows)} rows)")
    for row in rounds:
        if row["minCos"] < .99999 or row["maxAbs"] > 1e-4:
            raise ValueError(f"Numerical drift: {row}")
        exact = ((args.measurements.name == "default" and row["reference"] == "base")
                 or (args.measurements.name == "compare" and row["reference"] == "R3"
                     and row["version"] in ("full", "r3")))
        if exact and row["exactVectors"] != row["requests"]:
            raise ValueError(f"Expected byte-exact output: {row}")
    for row in ranks:
        if row["exact10"] != row["queries"]:
            raise ValueError(f"Changed top ten: {row}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--measurements", type=Path, required=True, help="compare directory"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--history", type=Path, default=os.getenv("EMBED_R3"), help="Optional archived R3 vectors"
    )
    parser.add_argument(
        "--versions", nargs="+", default=["base", "full", "r3"]
    )
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if (
        "base" not in args.versions
        or len(set(args.versions)) != len(args.versions)
        or "R3" in args.versions
        or any(not v.isalnum() for v in args.versions)
    ):
        parser.error("use unique alphanumeric names including base, R3 is reserved")
    analyze(args)
