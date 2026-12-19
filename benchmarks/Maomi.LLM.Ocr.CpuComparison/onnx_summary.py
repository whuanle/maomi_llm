"""Validate six balanced RGB-to-CTC trials and compare accuracy and resource use."""
import math
import sys
from pathlib import Path
from statistics import median
from summarize_nodes import check, read, save


def edits(x, y):
    costs = list(range(len(y) + 1))
    for i, a in enumerate(x, 1):
        row = [i]
        for j, b in enumerate(y, 1):
            row.append(min(row[-1] + 1, costs[j] + 1, costs[j - 1] + (a != b)))
        costs = row
    return costs[-1]


def summarize(folder, measurements):
    meta = [s.split("\t") for s in (measurements / "data/rows.tsv").read_text(encoding="utf8").splitlines()]
    if len(meta) != 176:
        raise ValueError("Expected 176 lines")
    records, summary, quality = [], [], []
    for version in ("v5", "v6"):
        predictions = [dict(id=line[0], truth=line[3]) for line in meta]
        for engine in ("simd", "onnx", "aligned"):
            baseline = read(folder / f"{version}-1-{engine}-1.json")
            if (baseline["engine"] != engine or baseline["version"] != version or
                    baseline["fp32"] != (engine != "simd") or not baseline["avx2"] or baseline["logical"] != 1):
                raise ValueError("Engine configuration")
            for pred, item in zip(predictions, baseline["outputs"], strict=True):
                if item["Id"] != pred["id"] or not 0 <= item["Score"] <= 1:
                    raise ValueError(item)
                pred[engine] = item["Text"]
                pred[engine + "_score"] = item["Score"]
                pred[engine + "_edits"] = edits(pred["truth"], item["Text"])
            for lanes in (1, 4):
                pooled_times = []
                for trial in range(1, 7):
                    run = read(folder / f"{version}-{lanes}-{engine}-{trial}.json")
                    check(run, baseline, lanes, 176)
                    if run["repeat"] != 1 or run["count"] != 176 or any(
                            row["Lane"] != i % lanes for i, row in enumerate(run["outputs"])):
                        raise ValueError("Lane distribution")
                    times = sorted(row["Ms"] for row in run["outputs"])
                    if abs(run["load"] - run["modelLoadMs"] - run["sessionInitMs"]) > .001:
                        raise ValueError("Load phases do not sum to load")
                    pooled_times.extend(times)
                    records.append(dict(model=version, lanes=lanes, engine=engine, trial=trial,
                                        p50=median(times), p95=times[math.ceil(176 * .95) - 1],
                                        p99=times[math.ceil(176 * .99) - 1],
                                        rate=176000 / run["wallMs"], cpu_ms=run["cpuMs"] / 176,
                                        alloc_bytes=run["allocated"] / 176,
                                        controlled_peak_mib=(run["controlledPeakBytes"] / 1048576
                                                             if run["controlledPeakBytes"] is not None else None),
                                        load=run["load"], model_load=run["modelLoadMs"],
                                        session_init=run["sessionInitMs"], first=run["firstMs"],
                                        cold=run["load"] + run["firstMs"],
                                        load_cpu=run["loadCpuMs"], load_managed_bytes=run["loadManagedBytes"],
                                        first_cpu=run["firstCpuMs"], first_managed_bytes=run["firstManagedBytes"],
                                        managed_heap_peak_bytes=run["managedHeapPeakBytes"],
                                        working_set_mib=run["workingSet"] / 1048576,
                                        private_mib=run["privateBytes"] / 1048576,
                                        sampled_peak_rss_mib=(run["processSampledPeakWorkingSetBytes"] /
                                                              1048576),
                                        sampled_peak_private_mib=(run["processSampledPeakPrivateBytes"] /
                                                                  1048576),
                                        working_set_load_delta_mib=(run["workingSetAfterLoad"] -
                                                                    run["workingSetBeforeLoad"]) / 1048576,
                                        private_load_delta_mib=(run["privateAfterLoad"] -
                                                                run["privateBeforeLoad"]) / 1048576,
                                        backend=run["backend"], gpu_peak_mib=run.get("gpuPeakMiB")))
                entry = dict(model=version, lanes=lanes, engine=engine)
                for key in list(records[-1])[4:]:
                    values = [row[key] for row in records[-6:]]
                    entry[key] = (round(median(values), 5) if all(
                        isinstance(value, (int, float)) for value in values
                    ) else values[0])
                    if not all(value == values[0] for value in values) and not all(
                            isinstance(value, (int, float)) for value in values):
                        raise ValueError(f"Inconsistent {key}")
                pooled_times.sort()
                entry.update(p50=round(median(pooled_times), 5),
                             p95=round(pooled_times[math.ceil(len(pooled_times) * .95) - 1], 5),
                             p99=round(pooled_times[math.ceil(len(pooled_times) * .99) - 1], 5),
                             latency_aggregation="pooled-request-samples")
                summary.append(entry)
                print(entry)
            for subset, rows in [
                ("all", predictions), ("crops", predictions[:48]), ("synthetic", predictions[48:])
            ]:
                errors = sum(r[engine + "_edits"] for r in rows)
                chars = sum(len(r["truth"]) for r in rows)
                quality.append(dict(model=version, engine=engine, subset=subset, lines=len(rows),
                                    exact=sum(r[engine] == r["truth"] for r in rows), chars=chars, edits=errors,
                                    cer=errors / chars, simd_matches=sum(r[engine] == r["simd"] for r in rows),
                                    max_score_delta=max(abs(r[engine + "_score"] - r["simd_score"]) for r in rows)))
        save(folder / f"{version}-predictions.csv", predictions)
    save(folder / "pairs.csv", records)
    save(folder / "summary.csv", summary)
    save(folder / "quality.csv", quality)


if __name__ == "__main__":
    summarize(*map(Path, sys.argv[1:]))
