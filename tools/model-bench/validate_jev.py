"""Reproducible JEV module compatibility and CPU benchmarks; no inference deps.

Exit 0: validation completed with the explicitly checked current support matrix.
--require-all returns 3 if any community model remains non-executable.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import time

from download import fetch, read_json, verify, write_json

ROOT = Path(__file__).resolve().parents[2]
BEN = ROOT / "benchmarks/Maomi.LLM.Jev.Benchmarks/bin/Release/net10.0/Maomi.LLM.Jev.Benchmarks.dll"
TESTS = ROOT / "tests/Maomi.LLM.Runtime.Tests/bin/Release/net10.0/Maomi.LLM.Runtime.Tests.dll"


def write_results(output, summary):
    lines = ["# JEV measured results", "", f"All models executable: **{summary['allModelsExecutable']}**.", "",
             "Compatibility results are actual Maomi load attempts. Null inference metrics mean inference did not run.", "",
             "| Model | Metadata MiB | Format | Architecture | Loaded | Load error |",
             "| --- | ---: | --- | --- | --- | --- |"]
    for row in summary["compatibility"]:
        model = Path(row["modelPath"])
        lines.append(f"| {model.parent.name}/{model.name} | {row['metadataMb']} | {row['format']} | {row['architecture'] or 'unknown'} | {row['loaded']} | {row['loadErrorCode'] or '-'} |")
    lines += ["", "Event reference benchmark: medians across fresh-process repeats. Allocation includes benchmark infrastructure.", "",
              "| Provider | Mode | Threads / sessions | Ops/s | p50 µs | p95 µs | p99 µs | Managed B/op | Controlled high water B |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    groups = {}
    for entry in summary["benchmarks"]:
        report = entry["report"]
        row = report["results"][0]
        key = (row["provider"], report["modeRequested"], report["threads"], report["sessions"])
        groups.setdefault(key, []).append(row)
    for (provider, mode, threads, sessions), rows in groups.items():
        med = lambda key: statistics.median(row[key] for row in rows)
        allocation = statistics.median(row["measuredManagedAllocatedBytes"] / row["operations"] for row in rows)
        lines.append(f"| {provider} | {mode} | {threads} / {sessions} | {med('throughputPerSecond'):.1f} | {med('p50Us'):.3f} | {med('p95Us'):.3f} | {med('p99Us'):.3f} | {allocation:.1f} | {max(row['controlledHighWaterBytes'] for row in rows)} |")
    lines += ["", "Timing scope: one fixed event stream per session, 256 warmups, DOTNET_TieredCompilation=0. Scalar/Auto are requested dispatch modes; selected mode is in each JSON. Load provider includes validation/mapping/disposal. No OS cache eviction. Runs share the workstation with other workloads; these are local baselines, not isolated capacity guarantees.", ""]
    (output / "results.md").write_text("\n".join(lines), "utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=Path("G:/models/maomi-bench"))
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/jev-loading")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--duration-ms", type=int, default=1000)
    parser.add_argument("--require-all", action="store_true")
    parser.add_argument("--download-q4", action="store_true", help="Acquire pinned JevOS Q4 with the verified resumable downloader")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 10 or not 100 <= args.duration_ms <= 60000:
        parser.error("repeats must be 1..10, duration-ms 100..60000")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name in ("summary.json", "results.md"):
        (output / name).unlink(missing_ok=True)
    root = args.model_root.resolve()
    commands, probes, measurements = [], [], []

    def run(name, command, expected=0):
        started = time.perf_counter()
        command = [str(x) for x in command]
        environment = os.environ.copy()
        if str(BEN) in command:
            environment["DOTNET_TieredCompilation"] = "0"
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=300, env=environment)
        (output / f"{name}.log").write_text(result.stdout + result.stderr, "utf-8")
        commands.append({"name": name, "command": [str(x) for x in command], "exitCode": result.returncode,
                         "expectedExitCode": expected, "wallMs": (time.perf_counter() - started) * 1000})
        write_json(output / "commands.json", commands)
        if result.returncode != expected:
            raise RuntimeError(f"{name}: exit {result.returncode}, expected {expected}; see {output / (name + '.log')}")
        print(f"{name}: exit={result.returncode}", flush=True)

    run("build", ["dotnet", "build", "benchmarks/Maomi.LLM.Jev.Benchmarks", "-c", "Release"])
    run("build-tests", ["dotnet", "build", "tests/Maomi.LLM.Runtime.Tests", "-c", "Release"])
    for suite in ("jev-parity", "jev-session", "capability", "memory"):
        run(suite, ["dotnet", TESTS, "--suite", suite, "--fixtures", ROOT / "tests/fixtures"])

    source = ROOT / "tests/fixtures/jev/maomi-jev-reference.gguf"
    reference_dir = root / "maomi-jev-reference"
    reference_dir.mkdir(parents=True, exist_ok=True)
    reference = reference_dir / source.name
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if reference.exists() and hashlib.sha256(reference.read_bytes()).hexdigest() != source_sha:
        raise RuntimeError(f"Preserving different existing reference: {reference}")
    if not reference.exists():
        shutil.copyfile(source, reference)
    write_json(reference_dir / "SOURCE.json", {"source": "tests/fixtures/jev/maomi-jev-reference.gguf",
               "sha256": source_sha, "bytes": reference.stat().st_size,
               "upstream": "alesha-pro/llm.asm", "revision": "31ec3af03ce17c3179488357e24adcf0b3db738e",
               "note": "Event recurrent reference, not a text decision checkpoint. No synthetic weights substituted."})

    cases = [("event-reference", reference)]
    lock = read_json(root / "catalog.lock.json")
    for model_id in ("jevos-v4", "jevembed-kalm-mini", "jevembed-qwen3-0.6b"):
        model = next(m for m in lock["models"] if m["id"] == model_id)
        entries = [e for e in model["files"] if e["file"].endswith(".safetensors") or e["file"] == "jevos-v4-q8_0.gguf"]
        for entry in entries:
            path = root / model_id / entry["file"]
            if not verify(path, entry):
                raise RuntimeError(f"Pinned model integrity failure: {path}")
            cases.append((model_id, path))
    q4 = root / "jevos-v4/jevos-v4-q4_k_m.gguf"
    api = read_json(root / "jevos-v4/hf-api.json")
    model = next(m for m in lock["models"] if m["id"] == "jevos-v4")
    if api["sha"] != model["revision"]:
        raise RuntimeError("JevOS snapshot revision differs from catalog lock")
    entry = next(e for e in api["siblings"] if e["rfilename"] == q4.name)
    if args.download_q4:
        downloaded = fetch(model, {"file": q4.name, "bytes": entry["size"], "sha256": entry["lfs"]["sha256"],
                           "url": f"https://huggingface.co/{model['repo']}/resolve/{api['sha']}/{q4.name}"}, root)
        write_json(q4.parent / "q4-download.json", {"repo": model["repo"], "revision": api["sha"], "file": downloaded})
    if not verify(q4, {"bytes": entry["size"], "sha256": entry["lfs"]["sha256"]}):
        raise RuntimeError(f"Verified Q4 model required: {q4}")
    cases.append(("jevos-v4-q4", q4))

    for name, path in cases:
        for metadata in ((16, 256) if path.suffix == ".gguf" and name != "event-reference" else (16,)):
            key = f"compat-{name}-{metadata}mb"
            run(key, ["dotnet", BEN, "--jev-compatibility", path, "--metadata-mb", metadata,
                      "--expect", "supported", "--json", output / f"{key}.json"], 0 if name == "event-reference" else 3)
            report = read_json(output / f"{key}.json")
            if any(report[field] for field in ("reservedAfterDispose", "activeSessionsAfterDispose", "reservedAfterInspect", "activeComputeAfterDispose", "queuedAfterDispose")):
                raise RuntimeError(f"Resource leak: {key}")
            if name != "event-reference" and report["loadErrorCode"] not in ("LimitExceeded", "UnsupportedArchitecture", "UnsupportedTensorType", "InvalidFormat"):
                raise RuntimeError(f"Unexpected rejection: {key}: {report['loadErrorCode']}")
            probes.append(report)

    # Each combination/repetition gets a fresh process. Performance runs are serial
    # to avoid competing benchmark processes. Never benchmark rejected checkpoints.
    for mode in ("scalar", "auto"):
        for threads, sessions in ((1, 1), (1, 4), (4, 1), (4, 4)):
            for provider in ("load", "jev"):
                for repeat in range(1, args.repeats + 1):
                    key = f"{provider}-{mode}-t{threads}-s{sessions}-r{repeat}"
                    run(key, ["dotnet", BEN, "--provider", provider, "--model", reference,
                              "--mode", mode, "--threads", threads, "--sessions", sessions,
                              "--warmup", 256, "--duration-ms", args.duration_ms, "--json", output / f"{key}.json"])
                    report = read_json(output / f"{key}.json")
                    if report["results"][0]["controlledReservedAfterBytes"] != 0:
                        raise RuntimeError(f"Benchmark leaked reservations: {key}")
                    measurements.append({"name": key, "report": report})

    summary = {"scope": "Maomi.LLM.Runtime.Jev CPU only; community rejections are incompatibilities, not inference wins.",
               "benchmarkEnvironment": {"DOTNET_TieredCompilation": "0"},
               "validationCompleted": True, "allModelsExecutable": all(r["loaded"] for r in probes),
               "compatibility": probes, "benchmarks": measurements, "commands": commands}
    write_json(output / "summary.json", summary)
    write_results(output, summary)
    print(f"Completed {len(probes)} probes, {len(measurements)} benchmarks; allModelsExecutable={summary['allModelsExecutable']}")
    return 3 if args.require_all and not summary["allModelsExecutable"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
