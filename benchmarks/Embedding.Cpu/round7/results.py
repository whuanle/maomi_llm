"""Require exact 67f0055 parity. Optionally measure drift from the separate R2/R3 archives."""

from collections import defaultdict
from statistics import median
import hashlib
import json
import os
import sys
import zipfile

import psutil
from run7 import lab, summary, exp
import numpy as np

audit = lab.audit
versions = ["base", "down"]


def micro():
    groups = defaultdict(lambda: defaultdict(list))
    digests = defaultdict(set)
    for v in versions:
        for row in audit.read(exp / f"{v}-micro.csv"):
            key = tuple(row[k] for k in ("width", "rows", "cols", "fold"))
            groups[key][v].append(float(row["ms"]))
            digests[key].add(row["sha256"])
    assert len(groups) == 49
    result = []
    for key, times in groups.items():
        assert len(digests[key]) == 1
        assert all(len(times[v]) == 5 for v in versions)
        a, b = [median(times[v]) for v in versions]
        result.append(
            dict(zip(("width", "rows", "cols", "fold"), key))
            | dict(base=a, down=b, deltaPct=round(100 * (b / a - 1), 2))
        )
    audit.emit("micro.csv", result)


def rankings(model, r, vectors, history):
    q, d = vectors["down", "query"], vectors["down", "doc"]
    for name in ["base"] + (["old", "new"] if history else []):
        old_q, old_d = vectors[name, "query"], vectors[name, "doc"]
        before = audit.rank(old_q, old_d)
        mixed = old_d.copy()
        mixed[::2] = d[::2]
        for pair, u, v in [
            ("newQ/oldD", q, old_d),
            ("oldQ/newD", old_q, d),
            ("newQ/newD", q, d),
            ("newQ/mixed", q, mixed),
        ]:
            same = audit.rank(u, v) == before
            if name == "base":
                assert same.all()
            yield dict(
                model=model,
                round=r,
                reference={"base": "67f0055", "old": "R2", "new": "R3"}[name],
                pair=pair,
                exact1=int(same[:, 0].sum()),
                exact5=int(same[:, :5].all(1).sum()),
                exact10=int(same.all(1).sum()),
            )


def replay(rounds, history):
    times, durations, ids, ranks, references = [], [], [], [], []
    row_checks = []
    for model in lab.run.models[10:]:
        for r in range(rounds):
            matrices, inputs, counts = {}, [], {}
            for mode, n, total in [("doc", 32, 7654), ("query", 100, 1270)]:
                stem = f"-{model}-{mode}-w4c8-r{r}"
                prefix = stem + "-compare"
                baseline = exp / ("base" + prefix)
                metadata, b = audit.vec(baseline)
                assert len(metadata) == n and sum(x[1] for x in metadata) == total
                assert [x[0] for x in metadata] == [
                    k for k, _ in lab.run.read(model, mode, r)
                ]
                assert all(x[2] == "False" for x in metadata)
                assert b.shape == (n, 896 if "kalm" in model else 1024)
                inputs.append(exp / ("base" + prefix + ".tsv"))
                counts.update({k: size for k, size, _ in metadata})
                for version in versions:
                    path = version + prefix
                    keys, a = audit.vec(exp / path)
                    matrices[version, mode] = a
                    assert audit.digest(exp / (path + ".tsv")) == audit.digest(
                        inputs[-1]
                    )
                    assert keys == metadata and a.tobytes() == b.tobytes()
                    if version == "down":
                        for (key, length, _), ref, current in zip(
                            keys, b, a, strict=True
                        ):
                            row_checks.append(
                                dict(
                                    model=model,
                                    mode=mode,
                                    round=r,
                                    key=key,
                                    tokens=length,
                                    base=hashlib.sha256(ref.tobytes()).hexdigest(),
                                    down=hashlib.sha256(current.tobytes()).hexdigest(),
                                )
                            )
                    req = audit.read(exp / (path + ".csv"))
                    assert req == audit.read(exp / "compare" / (path + ".csv"))
                    (tm,) = audit.read(exp / "compare" / (path + ".time"))
                    delays = sorted(float(x["end"]) - float(x["submit"]) for x in req)
                    assert [float(x["submit"]) for x in req] == [0] * 8 + sorted(
                        float(x["end"]) for x in req
                    )[:-8]
                    assert all(
                        float(x["submit"]) <= float(x["start"]) <= float(x["end"])
                        for x in req
                    )
                    if mode == "doc":
                        durations.extend(
                            dict(
                                model=model,
                                version=version,
                                round=r,
                                tokens=x["tokens"],
                                work_ms=float(x["end"]) - float(x["start"]),
                            )
                            for x in req
                        )
                    times.append(
                        dict(
                            model=model,
                            mode=mode,
                            round=r,
                            version=version,
                            requests=n,
                            tokens=total,
                            ms=tm["ms"],
                            p95=round(delays[(95 * n + 99) // 100 - 1], 5),
                            cpu=tm["cpu"],
                            peakMiB=tm["peak"],
                            reserved=tm["high"],
                            alloc=tm["allocated"],
                            maxAbs=np.max(abs(a - b)),
                            minCos=np.min((audit.norm(a) * audit.norm(b)).sum(1)),
                            maxNormErr=np.max(
                                abs(np.linalg.norm(a.astype(float), axis=1) - 1)
                            ),
                            sha256=audit.digest(exp / (path + ".bin")),
                        )
                    )
                if history:
                    for version in ["old", "new"]:
                        path = version + stem
                        keys, a = audit.vec(audit.history / path)
                        assert keys == metadata
                        matrices[version, mode] = a
                        references.append(
                            dict(
                                input=path,
                                maxAbs=np.max(abs(a - b)),
                                minCos=np.min((audit.norm(a) * audit.norm(b)).sum(1)),
                                sha256=audit.digest(audit.history / (path + ".bin")),
                            )
                        )
            if r == 0:
                ids.extend(audit.check_tokens(model, versions, inputs, counts))
            ranks.extend(rankings(model, r, matrices, history))
    for key, rows in [
        ("vectors", row_checks),
        ("rounds", times),
        ("duration", durations),
        ("tokenizer", ids),
        ("rank", ranks),
        ("references", references),
    ]:
        if rows:
            audit.emit(f"compare-{key}.csv", rows)
    summary.summarize("compare")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are needed for validation")
    psutil.Process().cpu_affinity([0, 2, 4, 6])
    os.environ.update(DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="4")
    lab.run.lab = exp
    micro()
    replay(3, "--history" in sys.argv)
    keys = {
        mode: list(json.loads((exp / f"{mode}-en.json").read_bytes()))
        for mode in ("doc", "query", "warm")
    }
    (exp / "keys.json").write_text(json.dumps(keys, indent=1))
    files = [
        exp / "keys.json",
        *exp.glob("*-micro.csv"),
        *exp.glob("compare/*.*"),
        exp / "cancellation.txt",
        exp / "compare-vectors.csv",
    ]
    with zipfile.ZipFile(
        exp / "records.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for path in sorted(files):
            z.write(path, path.relative_to(exp))
