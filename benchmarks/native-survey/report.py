"""Summarize the native-only runs against the archived SimdPaddleOCR results."""
import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "docs/benchmarks/module-cpu-20261213"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def percentile(times, fraction):
    return sorted(times)[math.ceil(fraction * len(times)) - 1]


def summarize_text(folder, out):
    raw = read(folder / "survey.csv")
    scaling = read(folder / "scale.csv")
    profiles = list(dict.fromkeys(r["profile"] for r in raw))
    check(len(profiles) == 30 and len(raw) == 60 and len(scaling) == 72, "Incomplete model inventory")
    rows = []
    for name in profiles:
        a, b = [r for r in raw if r["profile"] == name]
        check((a["lanes"], b["lanes"]) == ("1", "4"), name)
        for key in ("weight_bytes", "format", "tokens", "generated", "output_sha256"):
            check(a[key] == b[key], name + " " + key)
        item = dict(profile=name, format=a["format"], tokens=a["tokens"], generated=a["generated"])
        for r in (a, b):
            n = int(r["requests"])
            t = list(map(float, r["latencies_ms"].split()))
            check(len(t) == n and min(t) > 0 and int(r["peak_workers"]) <= int(r["lanes"]), name)
            lane = r["lanes"]
            item["p50_" + lane] = median(t)
            item["p95_" + lane] = percentile(t, .95)
            item["p99_" + lane] = percentile(t, .99)
            item["rate_" + lane] = n * 1000 / float(r["wall_ms"])
            item["allocated_" + lane] = int(r["managed_bytes"]) / n
            item["peak_mib_" + lane] = int(r["peak_controlled"]) / 1048576
        item["speedup"] = item["rate_4"] / item["rate_1"]
        item["efficiency_pct"] = 25 * item["speedup"]
        item["tail_ratio"] = item["p95_1"] / item["p50_1"]
        item["one_request_speedup"] = ""
        group = [r for r in scaling if r["profile"] == name]
        if group:
            check(len(group) == 8 and all(r["output_sha256"] == a["output_sha256"] for r in group), name)
            one, four = [median(float(r["ms"]) for r in group if r["permits"] == p) for p in ("1", "4")]
            item["one_request_speedup"] = one / four
        rows.append({k: round(v, 6) if isinstance(v, float) else v for k, v in item.items()})
    check(sum(r["one_request_speedup"] != "" for r in rows) == 9, "Scaling coverage")
    save(out / "text.csv", rows)
    save(out / "scale.csv", scaling)
    save(out / "survey.csv", raw)
    reuse = read(folder / "reuse.csv")
    check(len(reuse) == 4, "Missing reuse experiment")
    for row in reuse:
        name = row["profile"].removesuffix("-reuse")
        original, = [r for r in raw if r["profile"] == name and r["lanes"] == row["lanes"]]
        check(all(row[k] == original[k] for k in ("tokens", "generated", "output_sha256", "requests")), name)
    save(out / "reuse.csv", reuse)
    parity = read(folder / "parity.csv")
    check(len(parity) == 5 and all(math.isfinite(float(r["max_abs"])) for r in parity), "Format comparison")
    save(out / "parity.csv", parity)


def edits(x, y):
    costs = list(range(len(y) + 1))
    for i, a in enumerate(x, 1):
        row = [i]
        for j, b in enumerate(y, 1):
            row.append(min(row[-1] + 1, costs[j] + 1, costs[j - 1] + (a != b)))
        costs = row
    return costs[-1]


def summarize_ocr(folder, out):
    archive = [r for r in read(REFERENCE / "pairs.csv") if r["engine"] == "simd"]
    labels = read(REFERENCE / "v5-predictions.csv")
    check(len(labels) == 176 and len(archive) == 24, "Reference coverage")
    predictions = [dict(id=r["id"], truth=r["truth"]) for r in labels]
    records, quality, summary = [], [], []
    for model in ("v3-en", "v3-zh", "v4", "v5", "v6"):
        paired = model in ("v5", "v6")
        baseline = None
        for lanes in (1, 4):
            for trial in range(1, 7 if paired else 5 if model == "v4" else 3):
                data = json.loads((folder / "ocr" / f"{model}-{lanes}-{trial}.json").read_bytes())
                check(data["version"] == model and data["engine"] == "maomi" and data["lanes"] == lanes and
                      data["affinity"] == (256 if lanes == 1 else 1360) and data["dedicated"] == (lanes == 4) and
                      data["avx2"] and data["fp32"] and data["logical"] == 1 and data["warm"] == 4 and
                      data["count"] == 176 and data["repeat"] == 1 and len(data["outputs"]) == 176, model)
                times = []
                result = []
                for i, item in enumerate(data["outputs"]):
                    check(item["Id"] == predictions[i]["id"] and item["Lane"] == i % lanes and
                          0 <= item["Score"] <= 1, item["Id"])
                    times.append(item["Ms"])
                    result.append((item["Text"], item["Score"]))
                if baseline is None:
                    baseline = result
                check(result == baseline, (model, lanes, trial))
                records.append(dict(model=model, lanes=lanes, engine="gguf", trial=trial,
                                    p50=median(times), p95=percentile(times, .95), p99=percentile(times, .99), rate=176000/data["wallMs"],
                                    cpu_ms=data["cpuMs"]/176, alloc_bytes=data["allocated"]/176,
                                    controlled_peak_mib=(data["controlledPeakBytes"]/1048576
                                                         if data["controlledPeakBytes"] is not None else None),
                                    load=data["load"], first=data["firstMs"],
                                    cold=data["load"] + data["firstMs"]))
        ref = read(REFERENCE / f"{model}-predictions.csv") if paired else None
        if paired:
            for trial in (1, 2):
                data = json.loads((folder / "ocr" / f"{model}-strict-{trial}.json").read_bytes())
                check(not data["fp32"] and data["affinity"] == 256 and data["lanes"] == 1 and
                      data["engine"] == "maomi" and data["version"] == model and len(data["outputs"]) == 176, model)
                matches = sum(item["Id"] == predictions[i]["id"] and item["Text"] == baseline[i][0]
                              for i, item in enumerate(data["outputs"]))
                check(matches == 176, "Strict vs FP32 text changed")
                times = [item["Ms"] for item in data["outputs"]]
                records.append(dict(model=model, lanes=1, engine="strict", trial=trial,
                                    p50=median(times), p95=percentile(times, .95), p99=percentile(times, .99), rate=176000/data["wallMs"],
                                    cpu_ms=data["cpuMs"]/176, alloc_bytes=data["allocated"]/176,
                                    controlled_peak_mib=(data["controlledPeakBytes"]/1048576
                                                         if data["controlledPeakBytes"] is not None else None),
                                    load=data["load"], first=data["firstMs"],
                                    cold=data["load"] + data["firstMs"]))
        for i, (text, score) in enumerate(baseline):
            predictions[i][model] = text
            predictions[i][model + "_score"] = score
            if paired:
                check(ref[i]["id"] == predictions[i]["id"] and ref[i]["truth"] == predictions[i]["truth"], i)
                predictions[i][model + "_simd"] = ref[i]["simd"]
                predictions[i][model + "_simd_score"] = ref[i]["simd_score"]
        for subset in ("all", "ascii"):
            indices = [i for i, r in enumerate(predictions) if subset == "all" or r["truth"].isascii()]
            errors = sum(edits(predictions[i]["truth"], baseline[i][0]) for i in indices)
            chars = sum(len(predictions[i]["truth"]) for i in indices)
            quality.append(dict(model=model, subset=subset, n=len(indices),
                                exact=sum(predictions[i]["truth"] == baseline[i][0] for i in indices),
                                chars=chars, edits=errors, cer=errors/chars,
                                simd_matches=sum(ref[i]["simd"] == baseline[i][0] for i in indices) if paired else "",
                                max_delta=max(abs(float(ref[i]["simd_score"]) - baseline[i][1]) for i in indices) if paired else ""))
        for engine in (("gguf", "simd") if paired else ("gguf",)):
            group = [r for r in records + archive if r["model"] == model and r["engine"] == engine]
            item = dict(model=model, engine=engine)
            for n in (1, 4):
                for key in ("p50", "p95", "p99", "rate", "alloc_bytes", "cpu_ms",
                            "controlled_peak_mib", "cold"):
                    values = [float(r[key]) for r in group if int(r["lanes"]) == n and key in r]
                    item[key + "_" + str(n)] = median(values) if values else ""
            item["speedup"] = item["rate_4"]/item["rate_1"]
            item["efficiency_pct"] = item["speedup"] * 25
            item["tail_ratio"] = item["p95_1"]/item["p50_1"]
            summary.append({k: round(v, 6) if isinstance(v, float) else v for k, v in item.items()})
    save(out / "ocr.csv", summary)
    save(out / "trials.csv", records + archive)
    save(out / "predictions.csv", predictions)
    save(out / "quality.csv", quality)


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    output.mkdir(parents=True, exist_ok=True)
    summarize_text(source, output)
    summarize_ocr(source, output)
