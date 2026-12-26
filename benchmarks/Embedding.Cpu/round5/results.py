"""Check every vector, inspect first-layer reuse and package timing evidence."""

from lab import audit, replay, exp, run
from collections import defaultdict
from statistics import median
import zipfile
import json
import sys
from tokenizers import Tokenizer
import summary


def validate(rounds):
    audit.exp = replay.exp = summary.exp = exp
    allrows = defaultdict(list)
    for v in ("math", "both"):
        audit.audit("compare", rounds, v)
        for table in ("rank", "rounds", "duration", "tokenizer", "references"):
            for row in audit.read(exp / f"compare-{table}.csv"):
                if table == "rank":
                    row["candidate"] = v
                elif v == "both" and (
                    table == "references" or row.get("version") == "base"
                ):
                    continue
                allrows[table].append(row)
    for table, rows in allrows.items():
        audit.emit(f"compare-{table}.csv", rows)
    summary.summarize("compare")


def short():
    rows = []
    for m in run.models[10:]:
        for mode in ("doc", "query"):
            stem = f"-{m}-{mode}-w4c8-r0-"
            for v, tag in [("base", "quick"), ("math", "quick"), ("both", "combined")]:
                name = v + stem + tag
                ref = "base" + stem + "quick"
                assert audit.digest(exp / (name + ".tsv")) == audit.digest(
                    exp / (ref + ".tsv")
                )
                assert audit.digest(exp / (name + ".bin")) == audit.digest(
                    exp / (ref + ".bin")
                )
                req = audit.read(exp / tag / (name + ".csv"))
                times = audit.read(exp / tag / (name + ".time"))[0]
                rows.append(
                    dict(
                        model=m,
                        mode=mode,
                        version=v,
                        count=len(req),
                        ms=times["ms"],
                        cpu=times["cpu"],
                        sha256=audit.digest(exp / (name + ".bin")),
                    )
                )
    audit.emit("short.csv", rows)


def first():
    rows = []
    for m in run.models[10:]:
        hf = Tokenizer.from_file(str(run.root / m / "tokenizer.json"))
        for mode in ("doc", "query"):
            for key, text in run.read(m, mode):
                ids = hf.encode(text.strip(), add_special_tokens=False).ids + [151643]
                rows.append(
                    dict(
                        model=m,
                        mode=mode,
                        key=key,
                        tokens=len(ids),
                        unique=len(set(ids)),
                        saved=len(ids) - len(set(ids)) if len(ids) >= 64 else 0,
                    )
                )
    audit.emit("unique.csv", rows)


def arithmetic():
    groups = defaultdict(list)
    for flag in ("0", "1"):
        rows = audit.read(exp / "arithmetic" / f"math-{flag}.csv")
        assert len(rows) == 396 * 5
        for row in rows:
            assert row["hardware"] == str(flag == "1")
            if (
                flag == "1"
                and int(row["rows"]) in (177, 645)
                and int(row["width"]) in (128, 896, 1024)
            ):
                groups[row["op"], row["rows"], row["width"]].append(row)
    out = []
    for (op, n, w), rows in groups.items():
        out.append(
            dict(
                op=op,
                rows=n,
                width=w,
                baseUs=median(float(r["baseUs"]) for r in rows),
                mathUs=median(float(r["mathUs"]) for r in rows),
            )
        )
    audit.emit("math.csv", out)


def package():
    files = []
    for sub, n in [("quick", 8), ("combined", 4), ("compare", 36)]:
        assert len(list((exp / sub).glob("*.time"))) == n
        files.extend((exp / sub).glob("*.*"))
    for v in ("math", "both"):
        for suite, n in [("documents", 10), ("long", 6)]:
            path = exp / f"{v}-{suite}.json"
            data = json.loads(path.read_bytes())
            assert data["Passed"] == n and data["Failed"] == 0
            assert data["PackageHash"] == "dll:" + audit.digest(
                exp / v / "Maomi.LLM.Runtime.Embedding.JevEmbed.dll"
            )
            files.append(path)
    files.extend((exp / "arithmetic").glob("*.csv"))
    with zipfile.ZipFile(
        exp / "records.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for f in sorted(files):
            archive.write(f, f.relative_to(exp))


if __name__ == "__main__":
    audit.exp = exp
    short()
    first()
    arithmetic()
    if "full" in sys.argv:
        validate(3)
        package()
