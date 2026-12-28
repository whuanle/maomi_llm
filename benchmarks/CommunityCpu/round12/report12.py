"""Validate R12 replays against the existing references and rebuild the report tables."""
import json
import math
import statistics
from pathlib import Path, PurePosixPath
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round11"))
from audit_runs import (PLATFORMS, SETTINGS, detector, digest, resident_stats, tables,
                        translation_results)
from aggregate import FAMILIES, LAB, REF, aggregate, index_report, metrics, save, translation_runs
from report import tensor_checks
from translation import WEIGHTS

ROOT = LAB / "r12"
PROBES = [
    ("win", "formats", ("base", "export")),
    ("win", "packing", ("pack", "base")),
    ("linux", "mapping", ("base", "n64", "n128")),
]


def binaries():
    for platform in PLATFORMS:
        for version in (("base", "candidate", "pack") if platform == "win"
                        else ("base", "candidate", "n64", "n128")):
            apps = {"bin" if platform == "win" else "mt": [
                "Runner", "Maomi.LLM.Runtime", "Maomi.LLM.Runtime.Translation.Marian",
                "Maomi.LLM.Runtime.Translation.M2M100"]}
            if version in ("base", "candidate"):
                apps["vision"] = ["Maomi.LLM.VisionCpu", "Maomi.LLM.Runtime", "Maomi.LLM.Runtime.Vision.Yolo",
                                  "Maomi.LLM.Image.SkiaSharp", "Microsoft.ML.OnnxRuntime"]
            for app, modules in apps.items():
                for module in modules:
                    path = ROOT / platform / version / app / (module + ".dll")
                    yield dict(platform=platform, version=version, app=app, module=module, sha256=digest(path))


def check_probe(platform, group, family, version, turn, holdout=False):
    folder = ROOT / platform / group / family / f"{version}-{turn}"
    path = folder / "results.json"
    data = json.loads(path.read_bytes())
    s = data["summary"]
    command = json.loads((folder / "command.json").read_bytes())
    build = "base" if version == "export" else version
    app = ROOT / platform / build / ("bin" if platform == "win" else "mt")
    args = command["args"]
    if platform == "win":
        runner = app / "Runner.dll"
        weights = WEIGHTS[family]
        if version == "export":
            weights = weights.parent / "maomi-m2m100-f32/model.safetensors"
        output = path
    else:
        lab = PurePosixPath(args[0]).parents[2]
        runner = lab / build / "mt/Runner"
        weights = lab / ("marian-f32.gguf" if family == "marian" else f"{family}/model.safetensors")
        output = lab / group / family / folder.name / "results.json"
    runner_args = args[1:] if platform == "win" else args
    if (runner_args[:3] != [str(runner), family, str(weights)] or runner_args[5] != str(output)
            or s["path"] != str(weights) or s["layout"] != ("pool" if family == "marian" else "default")):
        raise ValueError((folder, args))
    module = "Marian" if family == "marian" else "M2M100"
    if (not (folder / "done").is_file() or s["remainingBudget"] or max(s["permitPeaks"]) > 4
            or command["runtime"] != digest(app / "Maomi.LLM.Runtime.dll")
            or s["runner"].lower() != digest(app / "Runner.dll")
            or s["assembly"].lower() != digest(app / f"Maomi.LLM.Runtime.Translation.{module}.dll")):
        raise ValueError(folder)
    split = "devtest" if holdout else "dev"
    corpus = REF / f"data/{split}.en-zh.jsonl"
    manifest = {r["id"]: r for r in map(json.loads, corpus.read_bytes().splitlines())}
    if holdout:
        filename = ("marian-f32.en-zh.devtest.batched.json" if family == "marian"
                    else f"{family}.en-zh.devtest.check.json")
        reference = REF.parent / "encoder/quality" / filename
        if s["input"] != corpus.name:
            raise ValueError(folder)
    else:
        reference = LAB / "translation" / f"{family}-en-zh" / f"maomi-{turn}/results.json"
        if (folder / "input.jsonl").read_bytes() != (LAB / f"dev-en-zh-{turn}.jsonl").read_bytes():
            raise ValueError(folder)
    rows = index_report(path, manifest, None if holdout else turn)
    expected = index_report(reference, manifest, None if holdout else turn)
    if len(rows) != (1012 if holdout else 100) or (holdout and list(rows) != list(manifest)):
        raise ValueError(folder)
    for key, row in rows.items():
        if (row["status"] not in ("ok", "limit") or row["status"] != expected[key]["status"]
                or row["output"] != expected[key]["output"]):
            raise ValueError((path, key))
    settings = tuple(s[k] for k in SETTINGS if group != "formats" or k != "path")
    if (s["family"], s["adapter"], s["clients"], s["cores"], s["workers"], s["affinity"], s["beam"]) != (
            family, "FilteredAdapter", 8, 4, 8, 85, 1):
        raise ValueError(folder)
    samples = resident_stats(folder / "samples.csv", s["seconds"])
    times = sorted(r["ms"] for r in rows.values())
    result = metrics(f"{platform}/{group}/{family}", version, str(turn), times, s["seconds"],
                     s["cpuMs"], s["peak"], s["loadMs"], s["firstMs"], len(rows))
    # Count all requests, including rows that hit the length limit, for resource costs.
    result["rate"] = s["success"] / s["seconds"]
    result.update(p99_ms=times[math.ceil(.99 * len(rows)) - 1], success=s["success"],
                  end_mib=s["rss"] / 2**20, disposed_mib=s["afterDispose"] / 2**20, **samples)
    hashes = dict(workload=result["workload"], engine=version, turn=turn,
                  samples_sha256=result.pop("samples_sha256"), result_sha256=digest(path),
                  reference_sha256=digest(reference), runtime_sha256=command["runtime"])
    return result, hashes, settings


def probes():
    checks, runs = [], []
    for platform, group, versions in PROBES:
        settings = set()
        for turn in range(3):
            for version in versions:
                row, hashes, config = check_probe(platform, group, FAMILIES[1], version, turn)
                runs.append(row)
                checks.append(hashes)
                settings.add(config)
        if len(settings) != 1:
            raise ValueError(group)
    save(HERE / "probe-rounds.csv", runs)
    save(HERE / "probe-medians.csv", aggregate(runs))
    save(HERE / "probe-checks.csv", checks)
    print("probes", len(runs), sum(row["n"] for row in runs))


def holdouts():
    runs = []
    cases = [
        ("win", "holdout", FAMILIES[2], ("candidate", "base")),
        ("win", "holdout", FAMILIES[0], ("base", "candidate")),
        ("win", "recheck", FAMILIES[0], ("candidate", "base")),
        ("linux", "holdout", FAMILIES[0], ("candidate",)),
        ("linux", "holdout", FAMILIES[1], ("candidate", "base")),
    ]
    for platform, group, family, versions in cases:
        settings = set()
        for version in versions:
            result, hashes, config = check_probe(platform, group, family, version, 0, True)
            settings.add(config)
            runs.append(dict(**result, **{k: v for k, v in hashes.items() if k.endswith("_sha256")}))
        if len(settings) != 1:
            raise ValueError(family)
    save(HERE / "holdout.csv", runs)
    print("holdout", len(runs), sum(row["n"] for row in runs))


def long_sentences():
    for platform in PLATFORMS:
        for turn in range(3):
            for task, engine, trial, folder in translation_runs(platform, "m2m100", turn, ROOT, "mt12", include_pairs=False):
                path, = [p for p in folder.rglob("*.json") if p.name != "command.json"]
                rows = json.loads(path.read_bytes())["results"]
                long = [row for row in rows if row["output"]["generated"] > 40]
                times = sorted(row["ms"] for row in long)
                yield dict(workload=task, engine=engine, turn=trial, n=len(times),
                           median_ms=statistics.median(times), p95_ms=times[math.ceil(.95 * len(times)) - 1],
                           last_ms=times[-1], queue_ms=statistics.median(row["queueMs"] for row in long))


def vision():
    checks = []
    rows = list(detector(checks, ROOT, groups=(("vision", "candidate"),)))
    rows.extend(detector(checks, ROOT, groups=(("reverse", "candidate"),), platforms=("linux",),
                         loads=(("skia", 100), ("adapter", 100))))
    if len(rows) != 72:
        raise ValueError("Incomplete vision runs")
    save(HERE / "yolo-rounds.csv", rows)
    save(HERE / "yolo-medians.csv", aggregate(rows))
    paired = []
    for row in rows:
        task = row["workload"]
        if task.startswith("linux/") and task.endswith("-100"):
            turn = int(row["turn"]) + (3 if "/reverse/" in task else 0)
            paired.append(dict(row, workload=task.replace("/reverse/", "/vision/"), turn=str(turn)))
    save(HERE / "linux-six.csv", aggregate(paired, "012345"))
    save(HERE / "boxes.csv", checks)
    save(HERE / "tensors.csv", list(tensor_checks(ROOT / "win", ROOT / "linux")))
    print("vision", len(rows), sum(row["n"] for row in rows))


if __name__ == "__main__":
    save(HERE / "assemblies.csv", list(binaries()))
    probes()
    vision()
    mt = translation_results(ROOT, "mt12", HERE)
    tables("mt", mt, lambda row: row["workload"] == "win/m2m100", "012345", HERE)
    save(HERE / "long-sentences.csv", list(long_sentences()))
    holdouts()
