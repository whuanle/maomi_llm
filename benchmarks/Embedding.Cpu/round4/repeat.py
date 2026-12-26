"""Separate Qwen3 query-only repeat, with reversed initial order."""

import sys
from replay import replay, exp
from audit import read, emit, digest, history
from statistics import median

tag = "repeat"
model = "jevembed-qwen3-0.6b"


def report():
    rows = []
    for version in ("base", "reuse"):
        for r in range(3):
            stem = f"-{model}-query-w4c8-r{r}"
            prefix = f"{version}{stem}-{tag}"
            tm = read(exp / tag / (prefix + ".time"))[0]
            req = read(exp / tag / (prefix + ".csv"))
            assert len(req) == 100 and sum(int(x["tokens"]) for x in req) == 1270
            assert digest(exp / (prefix + ".bin")) == digest(
                history / ("new" + stem + ".bin")
            )
            assert digest(exp / (prefix + ".tsv")) == digest(
                exp / (version + stem + "-p.tsv")
            )
            delays = sorted(float(x["end"]) - float(x["submit"]) for x in req)
            rows.append(
                dict(
                    model=model,
                    round=r,
                    version=version,
                    ms=tm["ms"],
                    p95=round(delays[94], 5),
                    cpu=tm["cpu"],
                    sha256=digest(exp / (prefix + ".bin")),
                )
            )
        print(version, median(x["p95"] for x in rows if x["version"] == version))
    emit("repeat.csv", rows)


if __name__ == "__main__":
    if "run" in sys.argv:
        replay("55", tag, 3, ["reuse", "base"], [model], ["query"])
    report()
