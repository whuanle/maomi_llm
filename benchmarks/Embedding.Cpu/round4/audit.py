"""Validate byte identity with R3 and all top-10 lists against frozen R2 and R3 vectors."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import hashlib
import csv
import math
import sys
import subprocess
import shutil
import numpy as np
from tokenizers import Tokenizer
from replay import run, exp
from pathlib import Path

history = Path(os.environ.get("EMBED_R3", "G:/embed-r3"))


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def emit(name, data):
    with (exp / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def vec(path):
    keys = read(Path(str(path) + ".csv"))
    a = np.fromfile(str(path) + ".bin", dtype="<f4").reshape(
        len(keys), int(keys[0]["dim"])
    )
    assert np.isfinite(a).all() and all(int(row["dim"]) == a.shape[1] for row in keys)
    return [(r["key"], int(r["tokens"]), r["truncated"]) for r in keys], a


def norm(a):
    v = a.astype("float64")
    lengths = np.linalg.norm(v, axis=1)
    assert np.max(abs(1 - lengths)) < 1e-5
    return v / lengths[:, None]


def rank(q, d):
    return np.argsort(-(norm(q) @ norm(d).T), axis=1, kind="stable")[:, :10]


def check_tokens(model, versions, inputs, counts):
    tokenizer = run.root / model / "tokenizer.json"
    hf = Tokenizer.from_file(str(tokenizer))
    expected = {
        k: hf.encode(s.strip(), add_special_tokens=False).ids + [151643]
        for mode in ["query", "doc"]
        for k, s in run.read(model, mode)
    }
    assert len(expected) == 132
    for v in versions:
        dll = "Maomi.LLM.Runtime.Embedding.JevEmbed.dll"
        shutil.copyfile(exp / v / dll, exp / "probe" / dll)
        data = subprocess.check_output(
            [
                "dotnet",
                exp / "probe/Maomi.LLM.JevEmbed.Tests.dll",
                "tokens",
                tokenizer,
                *inputs,
            ]
        )
        got = {
            key: list(map(int, ids.split(",")))
            for key, ids in (line.split("\t") for line in data.decode().splitlines())
        }
        assert got == expected and {k: len(ids) for k, ids in got.items()} == counts
        yield dict(
            model=model,
            version=v,
            inputs=len(got),
            ids=sum(counts.values()),
            tokenizer=digest(tokenizer),
            dll=digest(exp / v / dll),
            tokens=hashlib.sha256(data).hexdigest(),
        )


def audit(tag, rounds, candidate):
    times = []
    quality = []
    tokens = []
    durations = []
    hashes = []
    for model in run.models[10:]:
        for r in range(rounds):
            matrices = {}
            ids = {}
            inputs = []
            counts = {}
            for mode in ["query", "doc"]:
                stem = f"-{model}-{mode}-w4c8-r{r}"
                for ver in ["old", "new"]:
                    ids[ver, mode], matrices[ver, mode] = vec(history / (ver + stem))
                    hashes.append(
                        dict(
                            input=ver + stem,
                            sha256=digest(history / (ver + stem + ".bin")),
                        )
                    )
                assert ids["old", mode] == ids["new", mode]
                for ver in ["base", candidate]:
                    prefix = ver + stem + "-" + tag
                    key = ver, mode
                    ids[key], a = vec(exp / prefix)
                    matrices[key] = a
                    assert a.shape[1] == (896 if "kalm" in model else 1024)
                    assert digest(exp / (prefix + ".tsv")) == digest(
                        exp / ("base" + stem + "-" + tag + ".tsv")
                    )
                    assert ids[key] == ids["new", mode] and all(
                        t == "False" for k, n, t in ids[key]
                    )
                    b = matrices["new", mode]
                    assert a.tobytes() == b.tobytes()
                    req = read(exp / tag / (prefix + ".csv"))
                    tm = read(exp / tag / (prefix + ".time"))[0]
                    n = len(req)
                    delays = sorted(
                        float(row["end"]) - float(row["submit"]) for row in req
                    )
                    total = sum(k[1] for k in ids[key])
                    assert (n, total) == (
                        (100, 1270) if mode == "query" else (32, 7654)
                    )
                    if ver == "base":
                        inputs.append(exp / (prefix + ".tsv"))
                        counts.update({k: n for k, n, t in ids[key]})
                    if mode == "doc":
                        for row in req:
                            durations.append(
                                dict(
                                    model=model,
                                    version=ver,
                                    round=r,
                                    tokens=int(row["tokens"]),
                                    work_ms=float(row["end"]) - float(row["start"]),
                                )
                            )
                    times.append(
                        dict(
                            set=tag,
                            model=model,
                            mode=mode,
                            round=r,
                            version=ver,
                            requests=n,
                            tokens=total,
                            ms=tm["ms"],
                            p95=round(delays[math.ceil(0.95 * n) - 1], 5),
                            cpu=tm["cpu"],
                            peakMiB=tm["peak"],
                            reserved=tm["high"],
                            alloc=tm["allocated"],
                            maxAbs=np.max(abs(a - b)),
                            minCos=np.min((norm(a) * norm(b)).sum(1)),
                            maxNormErr=np.max(
                                abs(np.linalg.norm(a.astype(float), axis=1) - 1)
                            ),
                            sha256=digest(exp / (prefix + ".bin")),
                        )
                    )
            if not r:
                tokens.extend(check_tokens(model, ["base", candidate], inputs, counts))
            for idx in ["old", "new"]:
                old_q, old_d = matrices[idx, "query"], matrices[idx, "doc"]
                q, d = matrices[candidate, "query"], matrices[candidate, "doc"]
                before = rank(old_q, old_d)
                mixed = old_d.copy()
                mixed[::2] = d[::2]
                for pair, u, v in [
                    ("newQ/oldD", q, old_d),
                    ("oldQ/newD", old_q, d),
                    ("newQ/newD", q, d),
                    ("newQ/mixed", q, mixed),
                ]:
                    same = rank(u, v) == before
                    quality.append(
                        dict(
                            set=tag,
                            model=model,
                            round=r,
                            reference="R2" if idx == "old" else "R3",
                            pair=pair,
                            exact1=int(same[:, 0].sum()),
                            exact5=int(same[:, :5].all(1).sum()),
                            exact10=int(same.all(1).sum()),
                        )
                    )
                    assert same.all(), (model, idx, pair)
    for name, rows in [
        ("rounds", times),
        ("rank", quality),
        ("tokenizer", tokens),
        ("duration", durations),
        ("references", hashes),
    ]:
        emit(f"{tag}-{name}.csv", rows)


if __name__ == "__main__":
    audit(sys.argv[1], int(sys.argv[2]), sys.argv[3])
