"""Compare the raw before/after artifacts. Fail on missing trials or output drift."""
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

if not __debug__:
    raise RuntimeError("Run without -O so all benchmark invariants are checked.")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(name, rows):
    with (destination / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 10 if k.startswith("max_score_delta") else 6) if isinstance(v, float) else v for k, v in row.items()})


def metrics(samples, wall, allocated):
    n = len(samples)
    return dict(p50=median(samples), p95=sorted(samples)[math.ceil(.95 * n) - 1],
                rate=n * 1000 / wall, allocated=allocated / n)


def lines():
    original = {r["id"]: r for r in read_csv(prior / "predictions.csv")}
    rows = []
    for model in ("v3-en", "v3-zh", "v4", "v5", "v6"):
        reference = None
        for mode in ("task", "borrow"):
            for lanes in (1, 4):
                for trial in range(1, 4):
                    run = read_json(after / "ocr" / f"{model}-{mode}-{lanes}-{trial}.json")
                    assert run["engine"] == "maomi" and run["version"] == model and run["fp32"]
                    assert run["lanes"] == lanes and run["borrowed"] == (mode == "borrow")
                    assert run["dedicated"] == (mode == "task" and lanes == 4)
                    samples = run["outputs"]
                    output = {r["Id"]: (r["Text"], r["Score"]) for r in samples}
                    assert len(samples) == len(output) == len(original) == 176
                    if reference is None:
                        reference = output
                    assert output == reference, (model, mode, lanes, trial)
                    assert all(text == original[key][model] for key, (text, _) in output.items())
                    error = max(abs(score - float(original[key][model + "_score"]))
                                for key, (_, score) in output.items())
                    assert error <= 1e-4
                    rows.append(dict(model=model, mode=mode, lanes=lanes, trial=trial,
                                     **metrics([s["Ms"] for s in samples], run["wallMs"], run["allocated"]),
                                     peak_mib=run["peak"] / 2**20, max_score_delta=error))
        last = after / "ocr" / f"{model}-last.json"
        if last.exists():
            verification = read_json(last)
            assert verification["version"] == model and verification["borrowed"]
            assert len(verification["outputs"]) == 176
            assert {r["Id"]: (r["Text"], r["Score"]) for r in verification["outputs"]} == reference
    write("lines.csv", rows)
    summary = []
    for model, mode in dict.fromkeys((r["model"], r["mode"]) for r in rows):
        line = dict(model=model, mode=mode)
        for lanes in (1, 4):
            group = [r for r in rows if (r["model"], r["mode"], r["lanes"]) == (model, mode, lanes)]
            for key in ("p50", "p95", "rate", "allocated", "peak_mib", "max_score_delta"):
                line[f"{key}_{lanes}"] = median(r[key] for r in group)
        summary.append(line)
    write("ocr.csv", summary)


def pages():
    cases = []
    old = read_json(after / "oxr-before.json")
    for label in ("before", "1", "4"):
        run = read_json(after / f"oxr-{label}.json")
        assert all(run[key] == old[key] for key in ("ModelSha256", "Inputs", "Workers", "Mode"))
        assert run["FinalBytes"] == run["FinalSessions"] == run["FinalCompute"] == 0
        if label != "before":
            assert run["CpuPermits"] == int(label) == run["PeakCompute"]
        assert len(run["Samples"]) == len(old["Samples"]) == 2
        for sample, previous in zip(run["Samples"], old["Samples"]):
            output = sample["Output"]
            assert sample["Key"] == previous["Key"]
            assert all(output[k] == previous["Output"][k] for k in ("Text", "Tokens", "Termination"))
            stages = output.get("Stages") or {}
            cases.append(dict(version=label, page=sample["Key"], ms=sample["Ms"],
                              first_logits_ms=output["FirstLogitsMs"], tokens=output["Tokens"],
                              termination=output["Termination"], allocated_run=run["AllocatedBytes"],
                              **{key: stages.get(key, "") for key in ("ToPatchesMs", "VisionMs", "VisualHeadMs",
                                                                       "VisualEmbeddingMs", "PrefillMs")}))
    write("pages.csv", cases)


def measurements(path, size):
    rows = read_csv(path)
    result = {}
    for r in rows:
        key = (r["profile"].removesuffix("-reuse").removesuffix("-pool4"), int(r["lanes"]))
        times = list(map(float, r["latencies_ms"].split()))
        assert key not in result and len(times) == int(r["requests"]) and int(r["peak_workers"]) <= key[1]
        result[key] = (r, metrics(times, float(r["wall_ms"]), int(r["managed_bytes"])))
    assert len(result) == size and all((p, 1) in result and (p, 4) in result for p, _ in result)
    return result


def compare(name, before, current):
    rows = []
    for key, (new, values) in current.items():
        old, previous = before[key]
        for col in ("weight_bytes", "format", "generated", "tokens", "requests", "output_sha256"):
            assert old[col] == new[col], (key, col)
        row = dict(profile=new["profile"], lanes=key[1], tokens=int(new["tokens"]), generated=int(new["generated"]),
                   requests=int(new["requests"]), sha256=new["output_sha256"])
        for metric in previous:
            row["old_" + metric] = previous[metric]
            row[metric] = values[metric]
        row["allocation_drop_pct"] = 100 * (1 - values["allocated"] / previous["allocated"])
        row["peak_controlled_change"] = int(new["peak_controlled"]) - int(old["peak_controlled"])
        rows.append(row)
    write(name + ".csv", rows)


def refresh(data, kind):
    # Only these five packages changed after the inventory run.
    path = after / f"encoders-{kind}.csv"
    if path.exists():
        latest = measurements(path, 10)
        assert {p for p, _ in latest} == {"granite-embedding-small-english-r2", "all-mpnet-base-v2",
            "multilingual-e5-small", "paraphrase-multilingual-MiniLM-L12-v2", "nomic-embed-text-v1.5"}
        for key, (row, _) in latest.items():
            assert row["output_sha256"] == data[key][0]["output_sha256"]
        data.update(latest)
    return data


def scale(old_file, new_file, output):
    raw = []
    for path in (old_file, new_file):
        grouped = {}
        for r in read_csv(path):
            name, permits = r["profile"], int(r["permits"])
            group = grouped.setdefault(name, {1: [], 4: []})
            assert r["output_sha256"] == baseline[name, 1][0]["output_sha256"]
            assert int(r["peak"]) <= permits
            group[permits].append(float(r["ms"]))
        assert len(grouped) == 9 and all(len(v[p]) == 4 for v in grouped.values() for p in (1, 4))
        raw.append(grouped)
    summary = []
    for name, values in raw[1].items():
        prev = raw[0][name]
        summary.append(dict(profile=name, old_ms_1=median(prev[1]), old_ms_4=median(prev[4]),
                            ms_1=median(values[1]), ms_4=median(values[4]),
                            old_speedup=median(prev[1])/median(prev[4]),
                            speedup=median(values[1])/median(values[4])))
    write(output, summary)


def repeats():
    rows = []
    for i in (1, 2):
        old = measurements(after / f"repeat-old-{i}.csv", 12)
        new = measurements(after / f"repeat-new-{i}.csv", 12)
        assert old.keys() == new.keys()
        for (name, lanes), (r, v) in new.items():
            b, prev = old[name, lanes]
            assert b["output_sha256"] == r["output_sha256"] == baseline[name, lanes][0]["output_sha256"]
            rows.append(dict(profile=name, lanes=lanes, trial=i, old_p50=prev["p50"], p50=v["p50"],
                             old_rate=prev["rate"], rate=v["rate"], old_p95=prev["p95"], p95=v["p95"]))
    write("repeat.csv", rows)


if __name__ == "__main__":
    before, after, destination = map(Path, sys.argv[1:4])
    prior = Path(__file__).resolve().parents[2] / "docs/benchmarks/native-survey-2026-12-13"
    destination.mkdir(parents=True, exist_ok=True)
    lines()
    pages()
    baseline = measurements(before / "survey.csv", 60)
    compare("retained", baseline, measurements(after / "retained.csv", 16))
    compare("long", measurements(after / "long-before.csv", 42), refresh(measurements(after / "long-after.csv", 42), "long"))
    compare("text", baseline, refresh(measurements(after / "final.csv", 60), "short"))
    scale(before / "scale.csv", after / "final-scale.csv", "scale.csv")
    scale(after / "scale-check-old.csv", after / "scale-check-new.csv", "scale-check.csv")
    if (after / "repeat-old-1.csv").exists():
        repeats()
