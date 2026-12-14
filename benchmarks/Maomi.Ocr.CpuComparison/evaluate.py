import json
import sys
import collections
import statistics as st
import csv
from pathlib import Path


def ed(x, y):
    a = list(range(len(y) + 1))
    for i, c in enumerate(x, 1):
        b = [i]
        for j, d in enumerate(y, 1):
            b.append(min(a[j] + 1, b[-1] + 1, a[j - 1] + int(c != d)))
        a = b
    return a[-1]


def pct(a, p):
    import math

    return sorted(a)[math.ceil(p * len(a)) - 1]


def read(p):
    return json.loads(p.read_text())


work = Path(sys.argv[1])
meta = [
    line.split("\t")
    for line in (work / "data/rows.tsv").read_text(encoding="utf8").splitlines()
]
for d in [work / "v5", work / "v6"]:
    print("===", d)
    detail = {}
    summary = {}
    for e in ["simd", "maomi"]:
        single = [read(d / f"single-{e}-{i}.json") for i in range(1, 4)]
        rounds = [read(d / f"four-{e}-{i}.json") for i in range(1, 4)]
        four = rounds[0]
        detail[e] = four["outputs"]
        full = read(d / f"full-{e}.json")
        assert [(y["Id"], y["Text"], y["Score"]) for y in full["outputs"]] == [
            (y["Id"], y["Text"], y["Score"]) for y in detail[e]
        ]
        groups_to_measure = [("single", single), ("four", rounds), ("full", [full])]
        if e == "maomi":
            dedicated = [read(d / f"four-dedicated-{i}.json") for i in range(1, 4)]
            assert all(r["dedicated"] for r in dedicated)
            groups_to_measure.append(("dedicated", dedicated))
        results = {}
        for group, series in groups_to_measure:
            for r in series:
                assert (
                    r["engine"] == e
                    and r["version"] == d.name
                    and r["affinity"] == (256 if r["lanes"] == 1 else 0x550)
                )
                for i, y in enumerate(r["outputs"]):
                    reference = detail[e][i % r["count"]]
                    assert (y["Id"], y["Text"], y["Score"]) == (
                        reference["Id"],
                        reference["Text"],
                        reference["Score"],
                    )

            times = [y["Ms"] for r in series for y in r["outputs"]]
            n = len(times)
            assert all(
                y["Text"] == detail[e][i % 6]["Text"]
                for r in single
                for i, y in enumerate(r["outputs"])
            )
            results[group] = dict(
                n=n,
                rates=[len(r["outputs"]) * 1000 / r["wallMs"] for r in series],
                p50=st.median(times),
                p95=pct(times, 0.95),
                mean=st.mean(times),
                rate=n * 1000 / sum(r["wallMs"] for r in series),
                cpu_ms=sum(r["cpuMs"] for r in series) / n,
                peak_mib=st.median(r["peak"] for r in series) / 1048576,
                alloc=sum(r["allocated"] for r in series) / n,
                load=st.median(r["load"] for r in series),
                first=st.median(r["firstMs"] for r in series),
                loaded_first=st.median(r["load"] + r["firstMs"] for r in series),
            )
            print(
                e,
                group,
                {k: round(v, 3) for k, v in results[group].items() if k != "rates"},
            )
        summary[e] = results
    groups = collections.defaultdict(lambda: [0] * 8)
    with (d / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "ID",
                "truth",
                "Simd",
                "Maomi",
                "SimdEdits",
                "MaomiEdits",
                "SimdScore",
                "MaomiScore",
                "SimdMs",
                "MaomiMs",
            ]
        )
        for (k, _, _, t, _), a, b in zip(
            meta, detail["simd"], detail["maomi"], strict=True
        ):
            assert a["Id"] == b["Id"] == k
            x, y = a["Text"], b["Text"]
            w.writerow(
                [
                    k,
                    t,
                    x,
                    y,
                    ed(t, x),
                    ed(t, y),
                    a["Score"],
                    b["Score"],
                    a["Ms"],
                    b["Ms"],
                ]
            )
            if (t != x or x != y) and (
                "-" in k
                and k.split("-")[0] not in ["clean", "noise", "lowres", "tilt"]
                or x != y
            ):
                print(k, repr(t), repr(x), repr(y))
            for g in [k.split("-")[0], "all"]:
                groups[g] = [
                    i + j
                    for i, j in zip(
                        groups[g],
                        [
                            1,
                            len(t),
                            x == t,
                            y == t,
                            ed(x, t),
                            ed(y, t),
                            x == y,
                            abs(a["Score"] - b["Score"]),
                        ],
                    )
                ]
    for g, r in groups.items():
        print(g, r, round(100 * r[4] / r[1], 3))
    summary["groups"] = groups
    (d / "summary.json").write_text(json.dumps(summary, indent=2))
