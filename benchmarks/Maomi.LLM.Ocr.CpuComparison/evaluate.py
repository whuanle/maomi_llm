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
    result = json.loads(p.read_text())
    if result.get("schemaVersion") != 1:
        raise ValueError(f"{p}: unsupported OCR result schema")
    required = (
        "engine", "controlledPeakBytes", "peakWorkingSetBytes", "workingSet", "privateBytes",
        "processSampledPeakWorkingSetBytes", "processSampledPeakPrivateBytes",
        "gpuPeakMiB", "sampledGpuPeakMiB", "gpuProbeStatus", "modelLoadMs", "sessionInitMs",
        "managedHeapPeakBytes",
    )
    missing = [key for key in required if key not in result]
    if missing:
        raise ValueError(f"{p}: OCR result missing fields: {', '.join(missing)}")
    if result["engine"] == "simd" and result["controlledPeakBytes"] is not None:
        raise ValueError(f"{p}: Simd controlledPeakBytes must be null")
    if result["engine"] != "simd" and result["controlledPeakBytes"] is None:
        raise ValueError(f"{p}: Maomi controlledPeakBytes is missing")
    if result["modelLoadMs"] < 0 or result["sessionInitMs"] < 0:
        raise ValueError(f"{p}: load phase cannot be negative")
    if abs(result["load"] - result["modelLoadMs"] - result["sessionInitMs"]) > 0.001:
        raise ValueError(f"{p}: load phases do not sum to load")
    if result["managedHeapPeakBytes"] <= 0:
        raise ValueError(f"{p}: managed heap peak is missing")
    return result


def same_predictions(reference, actual, label, score_tolerance=5e-5):
    if len(reference) != len(actual):
        raise ValueError(f"{label}: output count changed")
    score_delta = 0.0
    for i, (expected, measured) in enumerate(zip(reference, actual, strict=True)):
        if (expected["Id"], expected["Text"]) != (measured["Id"], measured["Text"]):
            raise ValueError(f"{label}: output drift at {i}")
        score_delta = max(score_delta, abs(expected["Score"] - measured["Score"]))
    if score_delta > score_tolerance:
        raise ValueError(
            f"{label}: confidence drift {score_delta:g} exceeds {score_tolerance:g}"
        )
    return score_delta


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
        same_predictions(detail[e], full["outputs"], f"{d.name}/{e}/full")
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
                    same_predictions(
                        [reference], [y], f"{d.name}/{e}/{group}/{r['lanes']}"
                    )

            times = [y["Ms"] for r in series for y in r["outputs"]]
            n = len(times)
            assert all(
                y["Text"] == detail[e][i % 6]["Text"]
                for r in single
                for i, y in enumerate(r["outputs"])
            )
            gpu_values = [r.get("gpuPeakMiB") for r in series if r.get("gpuPeakMiB") is not None]
            if len(gpu_values) not in (0, len(series)):
                raise ValueError(f"{e}/{group}: mixed GPU availability")
            controlled_values = [r["controlledPeakBytes"] for r in series
                                 if r["controlledPeakBytes"] is not None]
            if len(controlled_values) not in (0, len(series)):
                raise ValueError(f"{e}/{group}: mixed controlled-memory availability")
            results[group] = dict(
                n=n,
                rates=[len(r["outputs"]) * 1000 / r["wallMs"] for r in series],
                p50=st.median(times),
                p95=pct(times, 0.95),
                p99=pct(times, 0.99),
                mean=st.mean(times),
                rate=n * 1000 / sum(r["wallMs"] for r in series),
                cpu_ms=sum(r["cpuMs"] for r in series) / n,
                controlled_peak_mib=(st.median(controlled_values) / 1048576
                                     if controlled_values else None),
                sampled_peak_rss_mib=st.median(
                    r["processSampledPeakWorkingSetBytes"]
                    for r in series
                ) / 1048576,
                sampled_peak_private_mib=st.median(
                    r["processSampledPeakPrivateBytes"]
                    for r in series
                ) / 1048576,
                alloc=sum(r["allocated"] for r in series) / n,
                load=st.median(r["load"] for r in series),
                first=st.median(r["firstMs"] for r in series),
                loaded_first=st.median(r["load"] + r["firstMs"] for r in series),
                load_cpu=st.median(r["loadCpuMs"] for r in series),
                load_managed_bytes=st.median(r["loadManagedBytes"] for r in series),
                first_cpu=st.median(r["firstCpuMs"] for r in series),
                first_managed_bytes=st.median(r["firstManagedBytes"] for r in series),
                working_set_before_load=st.median(r["workingSetBeforeLoad"] for r in series),
                working_set_after_load=st.median(r["workingSetAfterLoad"] for r in series),
                working_set_after_first=st.median(r["workingSetAfterFirst"] for r in series),
                working_set_after_run=st.median(r["workingSet"] for r in series),
                private_before_load=st.median(r["privateBeforeLoad"] for r in series),
                private_after_load=st.median(r["privateAfterLoad"] for r in series),
                private_after_first=st.median(r["privateAfterFirst"] for r in series),
                private_after_run=st.median(r["privateBytes"] for r in series),
                backend="cpu" if all(r["backend"] == "cpu" for r in series) else "mixed",
                gpu_peak_mib=st.median(gpu_values) if gpu_values else None,
                latency_aggregation="pooled-request-samples",
            )
            print(
                e,
                group,
                {
                    k: round(v, 3) if isinstance(v, (int, float)) else v
                    for k, v in results[group].items()
                    if k != "rates"
                },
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
    with (d / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        rows = []
        for engine, groups_by_engine in summary.items():
            if engine == "groups":
                continue
            for group, values in groups_by_engine.items():
                row = dict(model=d.name, engine=engine, group=group)
                row.update({key: value for key, value in values.items() if key != "rates"})
                row["rate_trials"] = " ".join(str(value) for value in values["rates"])
                rows.append(row)
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
