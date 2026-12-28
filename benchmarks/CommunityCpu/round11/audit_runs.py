"""Rebuild round 11 tables and compare exact translations, ordered files and boxes."""
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round9"))
from report import tensor_checks
from aggregate import FAMILIES, LAB, REF, aggregate, index_report, metrics, save, translation, translation_runs
from compare_boxes import compare
from summarize import read_csv

ROOT = LAB / "r11"
PLATFORMS = ("win", "linux")
SETTINGS = ("path", "runtime", "avx2", "vnni", "avx512", "fma", "family", "layout", "beam",
            "affinity", "clients", "cores", "workers", "adapter")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def assemblies():
    for platform in PLATFORMS:
        for version in ("base", "longview", "direct", "tuned", "balanced", "resident", "candidate", "trial"):
            apps = {}
            if version != "trial":
                apps["bin" if platform == "win" else "mt"] = [
                    "Runner", "Maomi.LLM.Runtime", "Maomi.LLM.Runtime.Translation.Marian",
                    "Maomi.LLM.Runtime.Translation.M2M100"]
            if version in ("base", "trial", "candidate"):
                apps["vision"] = ["Maomi.LLM.VisionCpu", "Maomi.LLM.Runtime", "Maomi.LLM.Runtime.Vision.Yolo",
                                  "Maomi.LLM.Image.SkiaSharp", "Microsoft.ML.OnnxRuntime"]
            for app, names in apps.items():
                for name in names:
                    path = ROOT / platform / version / app / (name + ".dll")
                    yield dict(platform=platform, version=version, app=app, module=name, sha256=digest(path))


def check_trade_binaries(rows):
    # The three mapping strategies must use identical runner and model binaries.
    for platform in PLATFORMS:
        modules = {}
        for row in rows:
            if row["platform"] == platform and row["version"] in ("tuned", "balanced", "resident"):
                modules.setdefault(row["module"], set()).add(row["sha256"])
        if len(modules.pop("Maomi.LLM.Runtime")) != 3 or any(len(hashes) != 1 for hashes in modules.values()):
            raise ValueError(f"Unexpected mapping comparison binaries on {platform}")


def percentiles(rows):
    ordered = sorted(rows, key=lambda r: r["ms"])
    return dict(p99_ms=ordered[98]["ms"], over40_in_last10=sum(r["output"]["generated"] > 40 for r in ordered[-10:]))


def translation_results(root=ROOT, linux_folder="mt11", output=HERE):
    checks, memory = [], []
    runs = list(translation(checks, root, linux_folder=linux_folder, memory=memory, pair_names=None))
    tails = {}
    for platform in PLATFORMS:
        for family in FAMILIES:
            settings = set()
            for turn in range(3):
                for task, engine, trial, folder in translation_runs(platform, family, turn, root, linux_folder, include_pairs=False):
                    path, = [p for p in folder.rglob("*.json") if p.name != "command.json"]
                    data = json.loads(path.read_bytes())
                    if engine != "ct2":
                        settings.add(tuple(data["summary"][key] for key in SETTINGS))
                    tails[task, engine, str(trial)] = percentiles(data["results"])
            if len(settings) != 1:
                raise ValueError((platform, family, settings))
    for row in runs:
        row.update(tails.pop((row["workload"], row["engine"], row["turn"])))
    if tails or len(runs) != 63:
        raise ValueError("Missing translation runs")
    save(output / "translation.csv", checks)
    save(output / "memory.csv", memory)
    return runs


def probes():
    for platform in PLATFORMS:
        cases = [
            ("mapping", ("base", "longview", "direct"), FAMILIES[:2], 3),
            ("trade", ("tuned", "balanced", "resident"), FAMILIES[1:2] if platform == "win" else FAMILIES[:2], 3),
        ]
        if platform == "win":
            cases.append(("ab", ("base", "tuned"), FAMILIES, 2))
        for group, versions, families, turns in cases:
            for family in families:
                for turn in range(turns):
                    runs = translation_runs(platform, family, turn, ROOT, "mt11", include_pairs=False)
                    reference = json.loads((next(runs)[3] / "results.json").read_bytes())
                    for version in versions:
                        folder = ROOT / platform / group / family / f"{version}-{turn}"
                        data = json.loads((folder / "results.json").read_bytes())
                        s = data["summary"]
                        if not (folder / "done").exists() or any(s[k] != reference["summary"][k] for k in SETTINGS):
                            raise ValueError(folder)
                        if s["success"] != 100 or s["remainingBudget"] or max(s["permitPeaks"]) > 4:
                            raise ValueError(folder)
                        for row, old in zip(data["results"], reference["results"], strict=True):
                            if row["status"] != "ok" or row["id"] != old["id"] or row["output"] != old["output"]:
                                raise ValueError((folder, row["id"]))
                        app = ROOT / platform / version / ("mt" if platform == "linux" else "bin")
                        if platform == "win":
                            command = json.loads((folder / "command.json").read_bytes())
                            if Path(command[1]) != app / "Runner.dll" or Path(command[6]) != folder / "results.json":
                                raise ValueError(folder)
                        module = "Marian" if family == "marian" else "M2M100"
                        for field, name in (("runner", "Runner"), ("assembly", f"Maomi.LLM.Runtime.Translation.{module}")):
                            if digest(app / f"{name}.dll") != s[field].lower():
                                raise ValueError((folder, name))
                        result = metrics(f"{platform}/{group}/{family}", version, str(turn),
                                         [r["ms"] for r in data["results"]], s["seconds"], s["cpuMs"],
                                         s["peak"], s["loadMs"], s["firstMs"], s["success"])
                        yield dict(**result, **percentiles(data["results"]), end_mib=s["rss"] / 2**20,
                                   disposed_mib=s["afterDispose"] / 2**20)


def detector(checks, lab=ROOT, groups=(("vision", "trial"), ("final", "candidate")),
             platforms=PLATFORMS, loads=(("skia", 100), ("adapter", 100), ("adapter", 1000))):
    for platform in platforms:
        root = lab / platform
        for group, variant in groups:
            for decoder, count in loads:
                label = f"{decoder}-{count}"
                for turn in range(3):
                    manifest = f"test{turn if count == 100 else 0}.txt"
                    base = root / "vision" / label / f"base-{turn}"
                    files = [row["file"] for row in read_csv(base / "samples.csv")]
                    for version in ("base", "ort", variant):
                        dest = root / group / label / f"{version}-{turn}"
                        s = json.loads((dest / "summary.json").read_bytes())
                        kind = "ort" if version == "ort" else "managed"
                        if (not (dest / "done").is_file() or s["samples"] != count or s["visibleCpus"] != 4
                                or (s["engine"], s["decoder"], s["threads"], s["workers"]) != (kind, decoder, 4, 1)
                                or s["options"]["ConfidenceThreshold"] != .25 or s["options"]["IouThreshold"] != .45
                                or s["args"][2] != manifest
                                or s["args"][4:] != [kind, "4", "1", str(count), "0.25", "0.45", decoder]):
                            raise ValueError(dest)
                        rows = read_csv(dest / "samples.csv")
                        if len(set(files)) != count or [r["file"] for r in rows] != files:
                            raise ValueError(dest)
                        out = root / "iou" / group / label / dest.name
                        compare(base, dest, out)
                        stats = json.loads((out / "summary.json").read_bytes())["0.25"]
                        if stats["images"] != count or stats["unmatched_old"] or stats["unmatched_new"]:
                            raise ValueError((dest, stats))
                        if kind == "managed":
                            with (base / "boxes.jsonl").open() as old, (dest / "boxes.jsonl").open() as current:
                                for a, b in zip(old, current, strict=True):
                                    if json.loads(a)["Boxes"] != json.loads(b)["Boxes"]:
                                        raise ValueError(dest)
                        task = f"{platform}/{group}/{label}"
                        checks.append(dict(workload=task, engine=version, turn=turn, **stats))
                        result = metrics(task, version, str(turn), [float(r["ms"]) for r in rows], s["seconds"],
                                         s["cpuMs"], s["peakBytes"], s["loadMs"], s["firstMs"], count)
                        for phase in ("decode_ms", "pre_ms", "infer_ms", "post_ms"):
                            result[phase] = statistics.mean(float(r[phase]) for r in rows)
                        result["allocated_mib"] = s["allocatedBytes"] / 2**20
                        yield result


def holdout(platform, version, families, *, sampled=False):
    corpus = REF / "data/devtest.en-zh.jsonl"
    manifest = {row["id"]: row for row in map(json.loads, corpus.read_bytes().splitlines())}
    if len(manifest) != 1012:
        raise ValueError(corpus)
    folder = "holdout" if version == "candidate" else f"holdout-{version}"
    if sampled:
        folder = "sample-" + version
    reference_group = "trade" if version in ("tuned", "balanced") else "mt11"
    for family in families:
        filename = ("marian-f32.en-zh.devtest.batched.json" if family == "marian"
                    else f"{family}.en-zh.devtest.check.json")
        baseline = REF.parent / "encoder/quality" / filename
        result = ROOT / platform / folder / (family + ".json")
        expected = index_report(baseline, manifest)
        rows = index_report(result, manifest)
        summary = json.loads(result.read_bytes())["summary"]
        reference = ROOT / platform / reference_group / family / f"{version}-0/results.json"
        recorded = json.loads(reference.read_bytes())["summary"]
        if (summary["input"] != corpus.name or list(rows) != list(manifest)
                or any(summary[k] != recorded[k] for k in (*SETTINGS, "runner", "assembly"))
                or summary["remainingBudget"] or max(summary["permitPeaks"]) > 4):
            raise ValueError(result)
        limits = []
        for key, row in rows.items():
            old = expected[key]
            if row["status"] != old["status"] or row["output"] != old["output"]:
                raise ValueError((result, key))
            if row["status"] == "limit":
                limits.append(manifest[key]["line"])
            elif row["status"] != "ok":
                raise ValueError((result, key))
        times = sorted(row["ms"] for row in rows.values())
        yield dict(platform=platform, family=family, version=version, exact=len(rows), success=summary["success"],
                   limits=" ".join(map(str, sorted(limits))), seconds=summary["seconds"],
                   peak_mib=summary["peak"] / 2**20, end_mib=summary["rss"] / 2**20,
                   disposed_mib=summary["afterDispose"] / 2**20, cpu_ms_per_request=summary["cpuMs"] / len(rows),
                   p95_ms=times[math.ceil(.95 * len(rows)) - 1], p99_ms=times[math.ceil(.99 * len(rows)) - 1],
                   reference_sha256=digest(baseline), result_sha256=digest(result))


def sampled_memory(platform, version):
    result, = holdout(platform, version, FAMILIES[1:2], sampled=True)
    path = ROOT / platform / ("sample-" + version) / "samples.csv"
    return dict(**result, **resident_stats(path, result["seconds"]))


def resident_stats(path, measured_seconds):
    samples = read_csv(path)
    times = [float(row["seconds"]) for row in samples]
    mib = [int(row["rss_bytes"]) / 2**20 for row in samples]
    intervals = [b - a for a, b in zip(times, times[1:])]
    duration = times[-1] - times[0]
    if duration < measured_seconds or min(intervals) <= 0 or min(mib) <= 0:
        raise ValueError(path)
    area = sum(dt * (a + b) / 2 for dt, a, b in zip(intervals, mib, mib[1:]))
    above_1400 = sum(dt for dt, value in zip(intervals, mib) if value > 1400)
    return dict(samples=len(samples), sampled_seconds=duration, max_gap_ms=max(intervals) * 1000,
                average_mib=area / duration, median_mib=statistics.median(mib),
                rss_p95_mib=sorted(mib)[math.ceil(.95 * len(mib)) - 1],
                gib_seconds=area / 1024, seconds_over_1400_mib=above_1400, samples_sha256=digest(path))


def tables(name, rows, special, turns, output=HERE):
    normal = aggregate([row for row in rows if not special(row)])
    extra = aggregate([row for row in rows if special(row)], turns)
    save(output / (name + "-rounds.csv"), rows)
    save(output / (name + "-medians.csv"), normal + extra)
    print(name, len(rows), "processes,", sum(row["n"] for row in rows), "samples")


def main():
    binaries = list(assemblies())
    check_trade_binaries(binaries)
    save(HERE / "assemblies.csv", binaries)
    mt = translation_results()
    tables("mt", mt, lambda row: row["workload"] == "win/m2m100", "012345")
    screening = list(probes())
    tables("probe", screening, lambda row: "/ab/" in row["workload"], "01")
    checks = []
    vision = list(detector(checks))
    if len(screening) != 75 or len(vision) != 108:
        raise ValueError("Incomplete run")
    save(HERE / "yolo-rounds.csv", vision)
    save(HERE / "yolo-medians.csv", aggregate(vision))
    save(HERE / "boxes.csv", checks)
    save(HERE / "tensors.csv", list(tensor_checks(ROOT / "win", ROOT / "linux")))
    long_runs = list(holdout("linux", "base", FAMILIES[:2]))
    long_runs.extend(holdout("linux", "candidate", FAMILIES))
    for platform in PLATFORMS:
        for version in ("tuned", "balanced"):
            long_runs.extend(holdout(platform, version, FAMILIES[1:2]))
    save(HERE / "holdout.csv", long_runs)
    print("holdout", len(long_runs), "processes,", sum(row["exact"] for row in long_runs), "samples")
    sampled = [sampled_memory(platform, version)
               for platform in PLATFORMS for version in ("tuned", "balanced")]
    save(HERE / "sampled.csv", sampled)
    print("sampled", len(sampled), "processes,", sum(row["exact"] for row in sampled), "samples")
    print("vision", len(vision), "processes,", sum(row["n"] for row in vision), "samples")


if __name__ == "__main__":
    main()
