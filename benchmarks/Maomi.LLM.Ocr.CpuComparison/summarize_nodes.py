"""Summarize single-lane node timings and uninstrumented paired runs."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median


SIMD_NODE_UNSUPPORTED = {
    "schemaVersion": 1,
    "status": "unsupported",
    "feature": "ocr-node-profile",
    "engine": "simd",
    "mode": "pinned-dll",
    "reason": (
        "SimdPaddleOCR node profiling is unsupported in pinned DLL mode; "
        "pinned assemblies remain uninstrumented timing references."
    ),
}


def read(path):
    run = json.loads(path.read_bytes())
    if run.get("schemaVersion") != 1:
        raise ValueError(f"{path}: unsupported OCR result schema")
    required = (
        "engine", "controlledPeakBytes", "peakWorkingSetBytes", "workingSet", "privateBytes",
        "processSampledPeakWorkingSetBytes", "processSampledPeakPrivateBytes",
        "gpuPeakMiB", "sampledGpuPeakMiB", "gpuProbeStatus",
    )
    missing = [key for key in required if key not in run]
    if missing:
        raise ValueError(f"{path}: OCR result missing fields: {', '.join(missing)}")
    if run["engine"] == "simd" and run["controlledPeakBytes"] is not None:
        raise ValueError(f"{path}: Simd controlledPeakBytes must be null")
    if run["engine"] != "simd" and run["controlledPeakBytes"] is None:
        raise ValueError(f"{path}: Maomi controlledPeakBytes is missing")
    return run


def check(run, baseline, lanes, total):
    for key in ("version", "engine", "fp32", "framework", "avx2"):
        if run[key] != baseline[key]:
            raise ValueError(key)
    if (run["lanes"] != lanes or run["logical"] != lanes or
            run["affinity"] != (256 if lanes == 1 else 1360)):
        raise ValueError("Affinity")
    if run["dedicated"] != (lanes == 4 and run["engine"] == "maomi"):
        raise ValueError("Worker policy")
    if len(run["outputs"]) != total or run["warm"] != 4:
        raise ValueError("Sample count")
    for i, output in enumerate(run["outputs"]):
        expected = baseline["outputs"][i % run["count"]]
        if (expected["Id"] != output["Id"] or expected["Text"] != output["Text"] or
                not math.isclose(expected["Score"], output["Score"], rel_tol=0, abs_tol=2e-5)):
            raise ValueError(output["Id"])


def save(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def nodes(folder, measurements, onnx=False, maomi_only=False):
    records, groups = [], []
    maomi_engine = "onnx" if onnx else "maomi"
    engines = (maomi_engine,) if maomi_only else ("simd", maomi_engine)
    for version in ("v5", "v6"):
        for engine in engines:
            baseline = (read(measurements / f"{version}-1-{engine}-1.json") if onnx
                        else read(measurements / version / f"full-{engine}.json"))
            for i in range(1, 5):
                path = folder / f"{version}-{engine}-{i}"
                run = read(path.with_suffix(".json"))
                check(run, baseline, 1, 48)
                stage = "backbone"
                times = Counter(
                    stem=0.0,
                    depthwise=0.0,
                    pointwise=0.0,
                    backbone=0.0,
                    horizontal=0.0,
                    sequence=0.0,
                    projection=0.0,
                    Preprocess=0.0,
                    Snapshot=0.0,
                    RentClear=0.0,
                    ReturnClear=0.0,
                    RuntimeRent=0.0,
                    RuntimeStep=0.0,
                    RuntimeScheduler=0.0,
                    RuntimeFinish=0.0,
                )
                if engine == "onnx":
                    with path.with_suffix(".tsv.resize").open(encoding="utf-8-sig") as f:
                        (row,) = csv.reader(f, delimiter="\t")
                        if row[1] != "Preprocess" or int(row[6]) != 48:
                            raise ValueError("Invalid preprocessing probe")
                        times["Preprocess"] = int(row[5]) * 1000 / (int(row[7]) * 48)
                if engine == "maomi":
                    with path.with_suffix(".tsv.clear").open(encoding="utf-8-sig") as f:
                        for _, op, _, size, _, ticks, count, hz in csv.reader(
                            f, delimiter="\t"
                        ):
                            if int(count) != 48:
                                raise ValueError("Scratch sample count")
                            if op in ("RentClear", "ReturnClear") and int(size) != (
                                2995200 if version == "v5" else 1336320
                            ):
                                raise ValueError("Scratch shape or sample count")
                            times[op] += int(ticks) * 1000 / (int(hz) * int(count))
                with path.with_suffix(".tsv").open(encoding="utf-8-sig") as f:
                    for idx, op, name, src, dst, ticks, count, hz in csv.reader(
                        f, delimiter="\t"
                    ):
                        if int(count) != 48:
                            raise ValueError("Node sample count")
                        ms = int(ticks) * 1000 / (int(hz) * int(count))
                        group = stage
                        if op == "CTC":
                            group = "projection"
                        elif op in ("Snapshot", "Preprocess"):
                            group = op
                        elif stage == "backbone" and op.startswith(("Conv", "DW")):
                            group = (
                                "stem"
                                if op == "Conv3x3"
                                else "depthwise"
                                if op.startswith("DW")
                                else "pointwise"
                            )
                        elif op == "Conv1x3":
                            group = "horizontal"
                        # Match Simd's fused v6 GELU and residual stores. The pinned
                        # Maomi graph records the four-op gate at the Div node.
                        if (
                            version == "v6"
                            and engine == "maomi"
                            and stage == "backbone"
                        ):
                            if op == "Div":
                                group = "stem" if name == "Div_1" else "pointwise"
                            if op == "Add":
                                group = "pointwise"
                            if op == "Conv1x1" and src.endswith("x1x1"):
                                group = "backbone"
                        if (
                            version == "v5"
                            and engine == "maomi"
                            and name
                            in ("Sigmoid.0", "Mul.144", "Sigmoid.10", "Mul.163")
                        ):
                            group = "horizontal"
                        if op in ("AveragePool", "AvgPool"):
                            stage = "sequence"
                        times[group] += ms
                        records.append(
                            dict(
                                model=version,
                                engine=engine,
                                trial=i,
                                index=idx,
                                op=op,
                                node=name,
                                src=src,
                                dst=dst,
                                group=group,
                                mean_ms=ms,
                            )
                        )
                if stage != "sequence" or not times["projection"]:
                    raise ValueError("No backbone boundary or projection recorded")
                runtime_times = (
                    "RuntimeRent",
                    "RuntimeStep",
                    "RuntimeScheduler",
                    "RuntimeFinish",
                )
                times["outside"] = run["wallMs"] / 48 - sum(
                    value for key, value in times.items() if key not in runtime_times
                )
                groups.append(
                    dict(
                        model=version,
                        engine=engine,
                        trial=i,
                        **times,
                        total=run["wallMs"] / 48,
                    )
                )
    save(folder / "nodes.csv", records)
    save(folder / "groups.csv", groups)
    for model in ("v5", "v6"):
        for engine in engines:
            series = [
                g for g in groups if g["model"] == model and g["engine"] == engine
            ]
            print(
                model,
                engine,
                {
                    k: round(median(g[k] for g in series), 4)
                    for k in groups[0]
                    if k not in ("trial", "engine", "model")
                },
            )
    if maomi_only:
        (folder / "unsupported.json").write_text(
            json.dumps(SIMD_NODE_UNSUPPORTED, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def pairs(folder, measurements):
    records = []
    for version in ("v5", "v6"):
        for lanes in (1, 4):
            for engine in ("simd", "maomi"):
                baseline = read(measurements / version / f"full-{engine}.json")
                for i in range(1, 5):
                    run = read(folder / f"{version}-{lanes}-{engine}-{i}.json")
                    check(run, baseline, lanes, 176)
                    times = sorted(x["Ms"] for x in run["outputs"])
                    records.append(
                        dict(
                            model=version,
                            lanes=lanes,
                            engine=engine,
                            trial=i,
                            p50=median(times),
                            p95=times[math.ceil(0.95 * 176) - 1],
                            rate=176000 / run["wallMs"],
                            cpu_ms=run["cpuMs"] / 176,
                            alloc_bytes=run["allocated"] / 176,
                            controlled_peak_mib=(run["controlledPeakBytes"] / 1048576
                                                 if run["controlledPeakBytes"] is not None else None),
                            load=run["load"],
                            first=run["firstMs"],
                        )
                    )
                print(
                    version,
                    lanes,
                    engine,
                    {
                        k: round(median(g[k] for g in records[-4:]), 3)
                        for k in list(records[0])[4:]
                    },
                )
    save(folder / "pairs.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--onnx", action="store_true")
    parser.add_argument(
        "--maomi-only",
        action="store_true",
        help="summarize Maomi-owned node data and mark Simd unsupported",
    )
    args = parser.parse_args()
    nodes(args.folder, args.measurements, args.onnx, args.maomi_only)
    if args.pairs:
        pairs(args.pairs, args.measurements)
