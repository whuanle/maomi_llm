"""Validate and report the serialized Maomi benchmark suite."""
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import median

from coverage_inventory import SCHEMA_VERSION, benchmark_cases


MIB = 1024 ** 2
RUN_SCHEMA_VERSION = 1
LOAD_PHASE_TOLERANCE_MS = .002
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
LEGACY_NODE_UNSUPPORTED = {
    "schemaVersion": 1,
    "status": "unsupported",
    "feature": "ocr-node-profile",
    "reason": (
        "SimdPaddleOCR node profiling requires a clean instrumentable source "
        "checkout; pinned DLL mode is supported for timing only."
    ),
}

CASES = benchmark_cases()
EXPECTED_NONOCR_PROFILES = {row["name"] for row in CASES if row["suite"] == "nonocr"}
EXPECTED_EXTRA_IDS = {row["name"] for row in CASES if row["suite"] == "extra"}
EXPECTED_OCR_MODELS = {
    row["name"].removeprefix("ocr-")
    for row in CASES if row["suite"].startswith("ocr-")
}
GPU_UNAVAILABLE_STATUSES = {"unavailable", "probe_error", "no_process_samples"}
OCR_METRIC_FIELDS = (
    "controlledPeakBytes", "peakWorkingSetBytes", "workingSet", "privateBytes",
    "workingSetBeforeLoad", "workingSetAfterLoad", "workingSetAfterFirst",
    "privateBeforeLoad", "privateAfterLoad", "privateAfterFirst",
    "processSampledPeakWorkingSetBytes", "processSampledPeakPrivateBytes",
    "processPeakWorkingSetBytes", "processPeakPrivateBytes",
    "gpuPeakMiB", "sampledGpuPeakMiB", "gpuProbeStatus",
    "modelLoadMs", "sessionInitMs", "managedHeapPeakBytes",
)


def check(value, message):
    if not value:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def canonical_sha256(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


FILE_IDENTITY_CACHE = {}


def check_file_binding(record, path_key, bytes_key, sha_key, label):
    path = Path(record[path_key])
    check(path.is_file(), f"{label}: benchmark input is missing: {path}")
    cached = FILE_IDENTITY_CACHE.get(path)
    if cached is None:
        cached = (path.stat().st_size, file_sha256(path))
        FILE_IDENTITY_CACHE[path] = cached
    check(int(record[bytes_key]) == cached[0], f"{label}: benchmark input size drift: {path}")
    check(str(record[sha_key]).lower() == cached[1], f"{label}: benchmark input hash drift: {path}")
    return str(path), cached[0], cached[1]


def check_artifact_binding(record, label):
    identity = record.get("benchmarkArtifactIdentitySha256")
    files = record.get("benchmarkArtifactFiles")
    check(isinstance(identity, str) and len(identity) == 64,
          f"{label}: missing benchmark artifact identity")
    check(isinstance(files, list) and files, f"{label}: missing benchmark artifact manifest")
    for item in files:
        check_file_binding(item, "path", "bytes", "sha256", f"{label} artifact")
    return identity.lower()


def check_profile_model_binding(record, profile, role):
    matches = [source for source in profile["inputs"] if source["role"] == role]
    check(len(matches) == 1, f"{profile['name']}: missing or duplicate {role} input")
    source = matches[0]
    actual = (record["model_input_path"], record["model_input_bytes"], record["model_input_sha256"])
    expected = (source["resolved_path"], source["bytes"], source["sha256"])
    check(actual == expected,
          f"{profile['name']}/{role}: benchmark process used a different model input")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * fraction) - 1]


def number(row, key):
    value = row[key]
    check(value != "", f"Missing {key}")
    return float(value)


def optional_number(row, key):
    value = row.get(key)
    return None if value in (None, "") else float(value)


def check_load_phases(model_load, session_init, load, label):
    for name, value in (("model", model_load), ("session", session_init), ("load", load)):
        check(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0,
              f"{label}: invalid {name} load milliseconds")
    check(math.isclose(model_load + session_init, load, rel_tol=0, abs_tol=LOAD_PHASE_TOLERANCE_MS),
          f"{label}: load phases do not sum to load")


def check_ocr_metrics(data, label):
    missing = [key for key in OCR_METRIC_FIELDS if key not in data]
    check(not missing, f"{label}: OCR result missing fields: {', '.join(missing)}")
    check_load_phases(data["modelLoadMs"], data["sessionInitMs"], data["load"], label)
    check(isinstance(data["managedHeapPeakBytes"], (int, float)) and
          math.isfinite(data["managedHeapPeakBytes"]) and data["managedHeapPeakBytes"] > 0,
          f"{label}: invalid managedHeapPeakBytes")
    controlled = data["controlledPeakBytes"]
    engine = data["engine"]
    if engine == "simd":
        check(controlled is None, f"{label}: Simd controlledPeakBytes must be null")
    else:
        check(engine in ("maomi", "onnx", "aligned"), f"{label}: unknown OCR engine {engine}")
        check(isinstance(controlled, (int, float)) and controlled >= 0,
              f"{label}: Maomi controlledPeakBytes must be Runtime HighWaterBytes")


def path_under(parent, child, *, strict=False):
    parent = parent.resolve()
    child = child.resolve()
    if strict and child == parent:
        return False
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def pair_by_lanes(rows, id_key="id"):
    result = {}
    for name in dict.fromkeys(row[id_key] for row in rows):
        group = [row for row in rows if row[id_key] == name]
        check(len(group) == 2 and sorted(int(row["lanes"]) for row in group) == [1, 4], name)
        result[name] = {int(row["lanes"]): row for row in group}
    return result


def profile_map(inventory):
    profiles = {row["name"]: row for row in inventory["profiles"]}
    check(len(profiles) == len(inventory["profiles"]), "Duplicate inventory profile")
    return profiles


def primary_input(profile):
    matches = [row for row in profile["inputs"] if row["relative_path"] == profile["relative_path"]]
    check(len(matches) == 1, f"{profile['name']}: missing or duplicate primary input")
    return matches[0]


def check_process_gpu(lane, key):
    value = lane.get("gpuPeakMiB", lane.get("process_peak_gpu_mib"))
    status = lane.get("gpuProbeStatus", lane.get("gpu_probe_status"))
    check(status not in (None, ""), f"{key}: missing GPU probe status")
    if status in GPU_UNAVAILABLE_STATUSES:
        check(value in (None, ""), f"{key}: unavailable GPU probe reported a value")


def check_inventory_asset(profile, source):
    path = Path(source["resolved_path"])
    check(source["status"] == "present", f"{profile['name']}: missing input {source['relative_path']}")
    check(path.is_file(), f"{profile['name']}: inventory input disappeared: {path}")
    check(path.stat().st_size == source["bytes"],
          f"{profile['name']}: input size drift: {path}")
    digest = source.get("sha256")
    check(isinstance(digest, str) and len(digest) == 64,
          f"{profile['name']}: inventory was not generated with --hash: {path}")
    check(file_sha256(path) == digest.lower(),
          f"{profile['name']}: input SHA-256 drift: {path}")


def load_inventory(root, repository):
    path = root / "coverage-inventory.json"
    check(path.is_file(), f"Missing coverage inventory: {path}")
    inventory = read_json(path)
    check(inventory.get("schemaVersion") == SCHEMA_VERSION, "Unsupported coverage inventory schema")
    check(inventory.get("policy") == {
        "commercial_ocr_excluded": True,
        "fresh_processes": True,
        "serialized": True,
        "download_weights": False,
    }, "Coverage inventory policy drift")
    check(inventory.get("metrics_contract", {}).get("schemaVersion") == SCHEMA_VERSION,
          "Coverage inventory metrics contract drift")
    expected_lane_policy = {
        "lanes": [1, 4],
        "logical_cpu_counts": {"1": 1, "4": 4},
        "windows_affinity_masks": {"1": 256, "4": 1360},
        "page_cache_policy": "Fresh process; the runner does not evict the OS page cache.",
        "dedicated_ocr_workers_at_four_lanes": True,
    }
    check(inventory.get("lane_policy") == expected_lane_policy, "Coverage lane policy drift")
    actual = profile_map(inventory)
    expected = {row["name"]: row for row in benchmark_cases()}
    check(set(actual) == set(expected),
          f"Coverage profile drift: missing={sorted(set(expected) - set(actual))}, "
          f"extra={sorted(set(actual) - set(expected))}")
    for name, expected_profile in expected.items():
        profile = actual[name]
        for key in ("suite", "catalog_ids", "relative_path", "group", "inputs"):
            if key != "inputs":
                check(profile.get(key) == expected_profile[key], f"{name}: inventory {key} drift")
        expected_inputs = expected_profile["inputs"]
        actual_inputs = [
            {key: row[key] for key in expected_inputs[0]}
            for row in profile["inputs"]
        ]
        check(actual_inputs == expected_inputs, f"{name}: inventory input definition drift")
        check(profile["lanes"] == [1, 4] and profile["status"] == "present",
              f"{name}: incomplete inventory")
        for source in profile["inputs"]:
            check_inventory_asset(profile, source)
            match = source.get("catalog_match", {})
            if source.get("source_lineage") == "catalog-source":
                check(match.get("status") == "matched-catalog-sha256",
                      f"{name}: catalog source is not hash-matched: {source['relative_path']} "
                      f"({match.get('status')})")
    catalog_path = repository / "src/Maomi.LLM.Models/catalog.json"
    check(inventory["catalog"] == "repo/src/Maomi.LLM.Models/catalog.json",
          "Coverage inventory catalog path drift")
    catalog = read_json(catalog_path)
    check(inventory["summary"]["catalog_entries"] == len(catalog), "Catalog count drift")
    return inventory


def summarize_nonocr(root, out, inventory):
    rows = read_csv(root / "nonocr" / "summary.csv")
    raw_rows = read_csv(root / "nonocr" / "survey.csv")
    expected_rows = 2 * len(EXPECTED_NONOCR_PROFILES)
    check(len(raw_rows) == expected_rows,
          f"Expected {expected_rows} raw non-OCR rows, got {len(raw_rows)}")
    raw = pair_by_lanes(raw_rows, "profile")
    check(len(rows) == expected_rows, f"Expected {expected_rows} non-OCR rows, got {len(rows)}")
    pairs = pair_by_lanes(rows, "profile")
    check(len(pairs) == len(EXPECTED_NONOCR_PROFILES),
          f"Expected {len(EXPECTED_NONOCR_PROFILES)} non-OCR profiles")
    check(set(pairs) == EXPECTED_NONOCR_PROFILES,
          f"Non-OCR coverage changed: missing={sorted(EXPECTED_NONOCR_PROFILES - set(pairs))}, "
          f"extra={sorted(set(pairs) - EXPECTED_NONOCR_PROFILES)}")
    inventory_profiles = profile_map(inventory)
    result = []
    for profile, lanes in pairs.items():
        one, four = lanes[1], lanes[4]
        raw_one, raw_four = raw[profile][1], raw[profile][4]
        source = primary_input(inventory_profiles[profile])
        for lane, measured in lanes.items():
            check_load_phases(number(measured, "model_load_ms"), number(measured, "session_init_ms"),
                              number(measured, "load_ms"), f"{profile}/{lane}")
        one_binding = check_file_binding(
            one, "model_input_path", "model_input_bytes", "model_input_sha256", f"{profile}/1"
        )
        four_binding = check_file_binding(
            four, "model_input_path", "model_input_bytes", "model_input_sha256", f"{profile}/4"
        )
        raw_bindings = {
            lane: check_file_binding(row, "modelPath", "modelBytes", "modelSha256", f"{profile}/{lane} raw")
            for lane, row in ((1, raw_one), (4, raw_four))
        }
        expected_binding = (source["resolved_path"], source["bytes"], source["sha256"])
        check(one_binding == four_binding == raw_bindings[1] == raw_bindings[4] == expected_binding,
              f"{profile}: benchmark process used a different model input")
        for key in ("format", "weight_bytes", "backend"):
            check(one[key] == four[key], f"{profile}: {key} changed")
        check(one["backend"] == four["backend"] == "cpu", f"{profile}: unexpected backend")
        check(one["format"].lower() == source["format"].lower(), f"{profile}: input format drift")
        check(int(float(one["weight_bytes"])) == source["bytes"], f"{profile}: input size drift")
        check(int(float(raw_one["logical"])) == 1 and int(float(raw_four["logical"])) == 4,
              f"{profile}: logical CPU count drift")
        check(raw_one["output_sha256"].lower() == raw_four["output_sha256"].lower() and
              len(raw_one["output_sha256"]) == 64, f"{profile}: output hash drift")
        for lane, measured in ((1, raw_one), (4, raw_four)):
            check(int(measured["requests"]) == len(measured["latencies_ms"].split()),
                  f"{profile}/{lane}: sample count drift")
        check_process_gpu(one, f"{profile}/1")
        check_process_gpu(four, f"{profile}/4")
        check(len(one["benchmark_artifact_identity_sha256"]) == 64,
              f"{profile}/1: missing benchmark artifact identity")
        check(one["benchmark_artifact_identity_sha256"] == four["benchmark_artifact_identity_sha256"],
              f"{profile}: benchmark artifact drift")
        rate_one, rate_four = number(one, "requests_per_second"), number(four, "requests_per_second")
        result.append({
            "profile": profile,
            "format": one["format"],
            "weight_bytes": int(float(one["weight_bytes"])),
            "load_ms_1": number(one, "load_ms"),
            "load_ms_4": number(four, "load_ms"),
            "model_load_ms_1": number(one, "model_load_ms"),
            "model_load_ms_4": number(four, "model_load_ms"),
            "session_init_ms_1": number(one, "session_init_ms"),
            "session_init_ms_4": number(four, "session_init_ms"),
            "first_ms_1": number(one, "first_ms"),
            "first_ms_4": number(four, "first_ms"),
            "p50_ms_1": number(one, "p50_ms"),
            "p95_ms_1": number(one, "p95_ms"),
            "p99_ms_1": number(one, "p99_ms"),
            "p50_ms_4": number(four, "p50_ms"),
            "p95_ms_4": number(four, "p95_ms"),
            "p99_ms_4": number(four, "p99_ms"),
            "rate_1": rate_one,
            "rate_4": rate_four,
            "speedup": rate_four / rate_one,
            "efficiency_pct": 25 * rate_four / rate_one,
            "requests_1": int(float(raw_one["requests"])),
            "requests_4": int(float(raw_four["requests"])),
            "logical_cpu_1": int(float(raw_one["logical"])),
            "logical_cpu_4": int(float(raw_four["logical"])),
            "affinity_mask_1": inventory["lane_policy"]["windows_affinity_masks"]["1"],
            "affinity_mask_4": inventory["lane_policy"]["windows_affinity_masks"]["4"],
            "output_sha256": raw_one["output_sha256"].lower(),
            "cpu_ms_request_1": number(one, "cpu_ms_per_request"),
            "cpu_ms_request_4": number(four, "cpu_ms_per_request"),
            "alloc_bytes_request_1": number(one, "managed_bytes_per_request"),
            "alloc_bytes_request_4": number(four, "managed_bytes_per_request"),
            "load_cpu_ms_1": number(one, "load_cpu_ms"),
            "load_cpu_ms_4": number(four, "load_cpu_ms"),
            "first_cpu_ms_1": number(one, "first_cpu_ms"),
            "first_cpu_ms_4": number(four, "first_cpu_ms"),
            "load_managed_bytes_1": number(one, "load_managed_bytes"),
            "load_managed_bytes_4": number(four, "load_managed_bytes"),
            "first_managed_bytes_1": number(one, "first_managed_bytes"),
            "first_managed_bytes_4": number(four, "first_managed_bytes"),
            "managed_heap_peak_bytes_1": number(one, "managed_heap_peak_bytes"),
            "managed_heap_peak_bytes_4": number(four, "managed_heap_peak_bytes"),
            "peak_controlled_bytes_1": number(one, "controlled_peak_bytes"),
            "peak_controlled_bytes_4": number(four, "controlled_peak_bytes"),
            "sampled_peak_rss_bytes_1": number(one, "process_sampled_peak_working_set_bytes"),
            "sampled_peak_rss_bytes_4": number(four, "process_sampled_peak_working_set_bytes"),
            "sampled_peak_private_bytes_1": number(one, "process_sampled_peak_private_bytes"),
            "sampled_peak_private_bytes_4": number(four, "process_sampled_peak_private_bytes"),
            "peak_rss_bytes_1": number(one, "process_peak_working_set_bytes"),
            "peak_rss_bytes_4": number(four, "process_peak_working_set_bytes"),
            "peak_private_bytes_1": number(one, "process_peak_private_bytes"),
            "peak_private_bytes_4": number(four, "process_peak_private_bytes"),
            "working_set_load_delta_bytes_1": (number(one, "working_set_after_load_bytes") -
                                                number(one, "working_set_before_load_bytes")),
            "working_set_first_delta_bytes_1": (number(one, "working_set_after_first_bytes") -
                                                 number(one, "working_set_after_load_bytes")),
            "private_load_delta_bytes_1": (number(one, "private_after_load_bytes") -
                                            number(one, "private_before_load_bytes")),
            "private_first_delta_bytes_1": (number(one, "private_after_first_bytes") -
                                             number(one, "private_after_load_bytes")),
            "gpu_peak_mib_1": optional_number(one, "process_peak_gpu_mib"),
            "gpu_peak_mib_4": optional_number(four, "process_peak_gpu_mib"),
            "sampled_gpu_peak_mib_1": optional_number(one, "process_sampled_peak_gpu_mib"),
            "sampled_gpu_peak_mib_4": optional_number(four, "process_sampled_peak_gpu_mib"),
            "gpu_probe_status_1": one["gpu_probe_status"],
            "gpu_probe_status_4": four["gpu_probe_status"],
            "model_input_path": one_binding[0],
            "model_input_bytes": one_binding[1],
            "model_input_sha256": one_binding[2],
            "benchmark_artifact_identity": one["benchmark_artifact_identity_sha256"].lower(),
            "backend": "cpu",
        })
    check(len({row["benchmark_artifact_identity"] for row in result}) == 1,
          "Non-OCR benchmark artifact changed between configurations")
    write_csv(out / "nonocr.csv", result)
    return result, read_json(root / "nonocr" / "environment.json")


def summarize_extra(root, out, inventory):
    reports = [read_json(path) for path in sorted((root / "extra").glob("*.json"))]
    expected_reports = 2 * len(EXPECTED_EXTRA_IDS)
    check(len(reports) == expected_reports,
          f"Expected {expected_reports} extra-format reports, got {len(reports)}")
    check(all(row.get("schemaVersion") == 1 for row in reports), "Unsupported extra-format schema")
    unsupported = [report for report in reports if "exitCode" in report]
    successful = [report for report in reports if "exitCode" not in report]
    check(len(successful) == expected_reports and not unsupported,
          f"Extra-format failures: {[row.get('id') for row in unsupported]}")
    successful_ids = {row["id"] for row in successful}
    expected_successful = EXPECTED_EXTRA_IDS
    check(successful_ids == expected_successful,
          f"Extra coverage changed: missing={sorted(expected_successful - successful_ids)}, "
          f"extra={sorted(successful_ids - expected_successful)}")
    inventory_profiles = profile_map(inventory)
    result = []
    for identifier, lanes in pair_by_lanes(successful).items():
        one, four = lanes[1], lanes[4]
        source = primary_input(inventory_profiles[identifier])
        one_identity = check_artifact_binding(one, f"{identifier}/1")
        four_identity = check_artifact_binding(four, f"{identifier}/4")
        check(one_identity == four_identity, f"{identifier}: benchmark artifact drift")
        one_binding = check_file_binding(
            one, "benchmarkModelPath", "benchmarkModelBytes", "benchmarkModelSha256", f"{identifier}/1"
        )
        four_binding = check_file_binding(
            four, "benchmarkModelPath", "benchmarkModelBytes", "benchmarkModelSha256", f"{identifier}/4"
        )
        expected_binding = (source["resolved_path"], source["bytes"], source["sha256"])
        check(one_binding == four_binding == expected_binding,
              f"{identifier}: benchmark model binding drifted from inventory")
        for key in ("kind", "format", "weightBytes", "backend"):
            check(one[key] == four[key], f"{identifier}: {key} changed")
        check(all(lane["backend"] == "cpu" for lane in (one, four)), f"{identifier}: backend")
        check(one["format"].lower() == source["format"].lower(), f"{identifier}: input format drift")
        check(one["weightBytes"] == source["bytes"], f"{identifier}: input size drift")
        check(one["logical"] == 1 and four["logical"] == 4, f"{identifier}: logical CPU count drift")
        check(one["affinity"] == 256 and four["affinity"] == 1360,
              f"{identifier}: affinity drift")
        check(one["output"] == four["output"], f"{identifier}: output drift")
        for measured, label in ((one, f"{identifier}/1"), (four, f"{identifier}/4")):
            check_load_phases(measured["modelLoadMs"], measured["sessionInitMs"], measured["loadMs"], label)
            check(measured["managedHeapPeakBytes"] > 0,
                  f"{label}: managed heap peak is missing")
        check_process_gpu(one, f"{identifier}/1")
        check_process_gpu(four, f"{identifier}/4")
        rate_one, rate_four = one["requestsPerSecond"], four["requestsPerSecond"]
        result.append({
            "id": identifier,
            "kind": one["kind"],
            "format": one["format"],
            "weight_bytes": one["weightBytes"],
            "load_ms_1": one["loadMs"],
            "load_ms_4": four["loadMs"],
            "model_load_ms_1": one["modelLoadMs"],
            "model_load_ms_4": four["modelLoadMs"],
            "session_init_ms_1": one["sessionInitMs"],
            "session_init_ms_4": four["sessionInitMs"],
            "first_ms_1": one["firstMs"],
            "first_ms_4": four["firstMs"],
            "p50_ms_1": one["p50Ms"],
            "p95_ms_1": one["p95Ms"],
            "p99_ms_1": one["p99Ms"],
            "p50_ms_4": four["p50Ms"],
            "p95_ms_4": four["p95Ms"],
            "p99_ms_4": four["p99Ms"],
            "rate_1": rate_one,
            "rate_4": rate_four,
            "speedup": rate_four / rate_one,
            "requests_1": one["count"],
            "requests_4": four["count"],
            "logical_cpu_1": one["logical"],
            "logical_cpu_4": four["logical"],
            "affinity_mask_1": one["affinity"],
            "affinity_mask_4": four["affinity"],
            "output_sha256": canonical_sha256(one["output"]),
            "cpu_ms_request_1": one["cpuMs"] / one["count"],
            "cpu_ms_request_4": four["cpuMs"] / four["count"],
            "alloc_bytes_request_1": one["allocatedBytes"] / one["count"],
            "alloc_bytes_request_4": four["allocatedBytes"] / four["count"],
            "load_cpu_ms_1": one["loadCpuMs"],
            "load_cpu_ms_4": four["loadCpuMs"],
            "first_cpu_ms_1": one["firstCpuMs"],
            "first_cpu_ms_4": four["firstCpuMs"],
            "load_managed_bytes_1": one["loadManagedBytes"],
            "load_managed_bytes_4": four["loadManagedBytes"],
            "first_managed_bytes_1": one["firstManagedBytes"],
            "first_managed_bytes_4": four["firstManagedBytes"],
            "managed_heap_peak_bytes_1": one["managedHeapPeakBytes"],
            "managed_heap_peak_bytes_4": four["managedHeapPeakBytes"],
            "peak_controlled_bytes_1": one["controlledPeakBytes"],
            "peak_controlled_bytes_4": four["controlledPeakBytes"],
            "sampled_peak_rss_bytes_1": one.get("processSampledPeakWorkingSetBytes",
                                                one["processPeakWorkingSetBytes"]),
            "sampled_peak_rss_bytes_4": four.get("processSampledPeakWorkingSetBytes",
                                                 four["processPeakWorkingSetBytes"]),
            "sampled_peak_private_bytes_1": one.get("processSampledPeakPrivateBytes",
                                                     one["processPeakPrivateBytes"]),
            "sampled_peak_private_bytes_4": four.get("processSampledPeakPrivateBytes",
                                                      four["processPeakPrivateBytes"]),
            "peak_rss_bytes_1": one["processPeakWorkingSetBytes"],
            "peak_rss_bytes_4": four["processPeakWorkingSetBytes"],
            "peak_private_bytes_1": one["processPeakPrivateBytes"],
            "peak_private_bytes_4": four["processPeakPrivateBytes"],
            "working_set_load_delta_bytes_1": one["workingSetAfterLoad"] - one["workingSetBeforeLoad"],
            "working_set_first_delta_bytes_1": one["workingSetAfterFirst"] - one["workingSetAfterLoad"],
            "private_load_delta_bytes_1": one["privateAfterLoad"] - one["privateBeforeLoad"],
            "private_first_delta_bytes_1": one["privateAfterFirst"] - one["privateAfterLoad"],
            "gpu_peak_mib_1": one.get("gpuPeakMiB"),
            "gpu_peak_mib_4": four.get("gpuPeakMiB"),
            "sampled_gpu_peak_mib_1": one.get("sampledGpuPeakMiB", one.get("gpuPeakMiB")),
            "sampled_gpu_peak_mib_4": four.get("sampledGpuPeakMiB", four.get("gpuPeakMiB")),
            "gpu_probe_status_1": one["gpuProbeStatus"],
            "gpu_probe_status_4": four["gpuProbeStatus"],
            "benchmark_artifact_identity": one_identity,
            "model_input_path": one_binding[0],
            "model_input_bytes": one_binding[1],
            "model_input_sha256": one_binding[2],
            "backend": "cpu",
        })
    unsupported_rows = []
    check(len({row["benchmark_artifact_identity"] for row in result}) == 1,
          "Extra-format benchmark artifact changed between configurations")
    write_csv(out / "extra.csv", result)
    write_csv(out / "unsupported.csv", unsupported_rows)
    return result, unsupported_rows


def ocr_record(data, path, source):
    check(data.get("schemaVersion") == RUN_SCHEMA_VERSION, f"{path}: unsupported OCR result schema")
    check_ocr_metrics(data, str(path))
    check_process_gpu(data, str(path))
    artifact_identity = check_artifact_binding(data, str(path))
    model_path, model_bytes, model_sha256 = check_file_binding(
        data, "benchmarkModelPath", "benchmarkModelBytes", "benchmarkModelSha256", str(path)
    )
    outputs = data["outputs"]
    check(len(outputs) == 176, f"{path}: expected 176 OCR outputs")
    canonical_outputs = [(item["Id"], item["Text"], item["Score"]) for item in outputs]
    times = [item["Ms"] for item in outputs]
    return {
        "source": source,
        "path": path.name,
        "model": data["version"],
        "engine": data["engine"],
        "lanes": int(data["lanes"]),
        "fp32": bool(data["fp32"]),
        "dedicated": bool(data["dedicated"]),
        "requests": len(outputs),
        "logical_cpu": int(data["logical"]),
        "affinity_mask": int(data["affinity"]),
        "output_sha256": canonical_sha256(canonical_outputs),
        "artifact_identity": artifact_identity,
        "model_input_path": model_path,
        "model_input_bytes": model_bytes,
        "model_input_sha256": model_sha256,
        "p50": median(times),
        "p95": percentile(times, .95),
        "p99": percentile(times, .99),
        "latencies_ms": times,
        "rate": len(outputs) * 1000 / data["wallMs"],
        "load": data["load"],
        "model_load": data["modelLoadMs"],
        "session_init": data["sessionInitMs"],
        "first": data["firstMs"],
        "cold": data["load"] + data["firstMs"],
        "cpu_ms_request": data["cpuMs"] / len(outputs),
        "alloc_bytes_request": data["allocated"] / len(outputs),
        "load_cpu": data["loadCpuMs"],
        "first_cpu": data["firstCpuMs"],
        "load_managed": data["loadManagedBytes"],
        "first_managed": data["firstManagedBytes"],
        "managed_heap_peak_bytes": data["managedHeapPeakBytes"],
        "peak_controlled_bytes": data["controlledPeakBytes"],
        "sampled_peak_rss_bytes": data["processSampledPeakWorkingSetBytes"],
        "sampled_peak_private_bytes": data["processSampledPeakPrivateBytes"],
        "peak_rss_bytes": data["peakWorkingSetBytes"],
        "peak_private_bytes": data["processPeakPrivateBytes"],
        "working_set_load_delta_bytes": data["workingSetAfterLoad"] - data["workingSetBeforeLoad"],
        "working_set_first_delta_bytes": data["workingSetAfterFirst"] - data["workingSetAfterLoad"],
        "private_load_delta_bytes": data["privateAfterLoad"] - data["privateBeforeLoad"],
        "private_first_delta_bytes": data["privateAfterFirst"] - data["privateAfterLoad"],
        "gpu_peak_mib": data.get("gpuPeakMiB"),
        "sampled_gpu_peak_mib": data.get("sampledGpuPeakMiB", data.get("gpuPeakMiB")),
        "gpu_probe_status": data["gpuProbeStatus"],
        "outputs": canonical_outputs,
    }


def aggregate_ocr(records, expected_trials):
    grouped = defaultdict(list)
    for record in records:
        grouped[(record["model"], record["engine"], record["lanes"])].append(record)
    check(set(grouped) == set(expected_trials),
          f"OCR coverage changed: missing={sorted(set(expected_trials) - set(grouped))}, "
          f"extra={sorted(set(grouped) - set(expected_trials))}")
    result = []
    for (model, engine, lanes), group in sorted(grouped.items()):
        check(len(group) == expected_trials[(model, engine, lanes)],
              f"{model}/{engine}/{lanes}: expected {expected_trials[(model, engine, lanes)]} trials, "
              f"got {len(group)}")
        baseline = group[0]["outputs"]
        check(all(row["outputs"] == baseline for row in group), f"{model}/{engine}/{lanes}: output drift")
        check(all(row["dedicated"] == (engine == "maomi" and lanes == 4) for row in group),
              f"{model}/{engine}/{lanes}: scheduling mode drift")
        for key in ("requests", "logical_cpu", "affinity_mask", "output_sha256", "gpu_probe_status",
                    "artifact_identity", "model_input_path", "model_input_bytes", "model_input_sha256"):
            check(all(row[key] == group[0][key] for row in group),
                  f"{model}/{engine}/{lanes}: {key} drift")
        values = {
            "source": group[0]["source"], "model": model, "engine": engine, "lanes": lanes,
            "trials": len(group), "backend": "cpu", "requests": group[0]["requests"],
            "logical_cpu": group[0]["logical_cpu"], "affinity_mask": group[0]["affinity_mask"],
            "output_sha256": group[0]["output_sha256"],
            "gpu_probe_status": group[0]["gpu_probe_status"],
            "artifact_identity": group[0]["artifact_identity"],
            "model_input_path": group[0]["model_input_path"],
            "model_input_bytes": group[0]["model_input_bytes"],
            "model_input_sha256": group[0]["model_input_sha256"],
            "latency_aggregation": "pooled-request-samples",
            "trial_aggregation": "median-for-non-latency-metrics",
        }
        first_samples = [row["first"] for row in group]
        values.update({
            "first_p50": median(first_samples),
            "first_p95": percentile(first_samples, .95),
            "first_p99": percentile(first_samples, .99),
        })
        pooled_latencies = [sample for row in group for sample in row["latencies_ms"]]
        check(len(pooled_latencies) == len(group) * 176,
              f"{model}/{engine}/{lanes}: pooled latency sample count drift")
        values.update({
            "p50": median(pooled_latencies),
            "p95": percentile(pooled_latencies, .95),
            "p99": percentile(pooled_latencies, .99),
        })
        for key in ("rate", "load", "model_load", "session_init", "first", "cold", "cpu_ms_request",
                    "alloc_bytes_request", "load_cpu", "first_cpu", "load_managed", "first_managed",
                    "managed_heap_peak_bytes", "peak_controlled_bytes",
                    "sampled_peak_rss_bytes", "sampled_peak_private_bytes",
                    "peak_rss_bytes", "peak_private_bytes",
                    "working_set_load_delta_bytes",
                    "working_set_first_delta_bytes", "private_load_delta_bytes",
                    "private_first_delta_bytes", "gpu_peak_mib", "sampled_gpu_peak_mib"):
            samples = [row[key] for row in group]
            if key in ("peak_controlled_bytes", "gpu_peak_mib", "sampled_gpu_peak_mib"):
                available = [sample for sample in samples if sample is not None]
                check(len(available) in (0, len(samples)),
                      f"{model}/{engine}/{lanes}: mixed {key} availability")
                values[key] = median(available) if available else None
            else:
                values[key] = median(samples)
        result.append(values)
    return result, grouped


def summarize_ocr(root, out, inventory):
    native = []
    for path in sorted((root / "ocr-native").glob("*.json")):
        data = read_json(path)
        if data.get("engine") == "maomi" and data.get("fp32") is True:
            native.append(ocr_record(data, path, "native"))
    inventory_profiles = profile_map(inventory)
    for record in native:
        check_profile_model_binding(record, inventory_profiles[f"ocr-{record['model']}"], "maomi-gguf")
    check(len(native) >= 40, f"Incomplete native OCR trials: {len(native)}")
    native_trials = {}
    for model in EXPECTED_OCR_MODELS:
        trials = 6 if model in ("v5", "v6") else 4 if model == "v4" else 2
        for lanes in (1, 4):
            native_trials[(model, "maomi", lanes)] = trials
    native_summary, native_groups = aggregate_ocr(native, native_trials)
    paired_paths = sorted((root / "ocr-paired" / "paired").glob("*.json"))
    paired = [ocr_record(read_json(path), path, "paired") for path in paired_paths]
    for record in paired:
        role = "maomi-gguf" if record["engine"] == "maomi" else "simd-onnx"
        check_profile_model_binding(record, inventory_profiles[f"ocr-{record['model']}"], role)
    check(len(paired) == 32, f"Expected 32 paired OCR trials, got {len(paired)}")
    paired_trials = {
        (model, engine, lanes): 4
        for model in ("v5", "v6")
        for engine in ("maomi", "simd")
        for lanes in (1, 4)
    }
    paired_summary, paired_groups = aggregate_ocr(paired, paired_trials)
    selected = [row for row in native_summary if row["model"] not in ("v5", "v6")]
    selected += paired_summary
    native_models = {row["name"].removeprefix("ocr-")
                     for row in CASES if row["suite"] == "ocr-native"}
    paired_models = {row["name"].removeprefix("ocr-")
                     for row in CASES if row["suite"] == "ocr-paired"}
    expected_ocr_rows = 2 * (len(native_models) + 2 * len(paired_models))
    check(len(selected) == expected_ocr_rows,
          f"Expected {expected_ocr_rows} Maomi/Simd OCR result rows")
    for source in ("native", "paired"):
        check(len({row["artifact_identity"] for row in selected if row["source"] == source}) == 1,
              f"{source} OCR benchmark artifact drifted")
    write_csv(out / "ocr.csv", selected)
    quality = []
    for model in ("v5", "v6"):
        maomi = paired_groups[(model, "maomi", 1)][0]["outputs"]
        simd = paired_groups[(model, "simd", 1)][0]["outputs"]
        check([item[0] for item in maomi] == [item[0] for item in simd], f"{model}: OCR IDs changed")
        quality.append({
            "model": model,
            "lines": len(maomi),
            "text_matches": sum(left[1] == right[1] for left, right in zip(maomi, simd)),
            "max_score_delta": max(abs(left[2] - right[2]) for left, right in zip(maomi, simd)),
        })
    write_csv(out / "ocr-quality.csv", quality)
    strict_paths = sorted((root / "ocr-native").glob("*-strict-*.json"))
    check(len(strict_paths) == 4, "Missing strict OCR comparison trials")
    for path in strict_paths:
        strict = read_json(path)
        check_ocr_metrics(strict, str(path))
        baseline = native_groups[(strict["version"], "maomi", 1)][0]["outputs"]
        actual = [(item["Id"], item["Text"], item["Score"]) for item in strict["outputs"]]
        check([(item[0], item[1]) for item in actual] == [(item[0], item[1]) for item in baseline],
              f"{path}: strict precision changed OCR text")
    return selected, quality


def summarize_onnx(root, out, inventory):
    rows = read_csv(root / "onnx" / "summary.csv")
    check(len(rows) == 12, f"Expected 12 ONNX summary rows, got {len(rows)}")
    check({row["model"] for row in rows} == {"v5", "v6"}, "ONNX model coverage")
    check({row["engine"] for row in rows} == {"simd", "onnx", "aligned"}, "ONNX engine coverage")
    check({int(row["lanes"]) for row in rows} == {1, 4}, "ONNX lane coverage")
    check(all(row["backend"] == "cpu" for row in rows), "Unexpected ONNX backend")
    expected = {(model, engine, lanes) for model in ("v5", "v6")
                for engine in ("simd", "onnx", "aligned") for lanes in (1, 4)}
    actual = {(row["model"], row["engine"], int(row["lanes"])) for row in rows}
    check(len(actual) == len(rows) and actual == expected, "Incomplete or duplicate ONNX coverage")
    result = []
    inventory_profiles = profile_map(inventory)
    for row in rows:
        model, engine, lanes = row["model"], row["engine"], int(row["lanes"])
        trials = []
        for trial in range(1, 7):
            path = root / "onnx" / f"{model}-{lanes}-{engine}-{trial}.json"
            data = read_json(path)
            check(data.get("schemaVersion") == RUN_SCHEMA_VERSION,
                  f"{path}: unsupported ONNX result schema")
            check_ocr_metrics(data, str(path))
            check_process_gpu(data, str(path))
            check(data["model"] == model if "model" in data else data["version"] == model,
                  f"{path}: model drift")
            check(data["engine"] == engine and data["lanes"] == lanes,
                  f"{path}: engine or lane drift")
            check(data["logical"] == lanes and data["affinity"] == (256 if lanes == 1 else 1360),
                  f"{path}: CPU placement drift")
            check(len(data["outputs"]) == 176, f"{path}: output count drift")
            data["artifact_identity"] = check_artifact_binding(data, str(path))
            data["model_binding"] = check_file_binding(
                data, "benchmarkModelPath", "benchmarkModelBytes", "benchmarkModelSha256", str(path)
            )
            trials.append(data)
        output_hashes = {
            canonical_sha256([(item["Id"], item["Text"], item["Score"]) for item in data["outputs"]])
            for data in trials
        }
        check(len(output_hashes) == 1, f"{model}/{engine}/{lanes}: ONNX output drift")
        statuses = {data["gpuProbeStatus"] for data in trials}
        check(len(statuses) == 1, f"{model}/{engine}/{lanes}: mixed GPU probe status")
        identities = {data["artifact_identity"] for data in trials}
        check(len(identities) == 1, f"{model}/{engine}/{lanes}: benchmark artifact drift")
        model_bindings = {data["model_binding"] for data in trials}
        check(len(model_bindings) == 1, f"{model}/{engine}/{lanes}: model input drift")
        pooled_latencies = [item["Ms"] for data in trials for item in data["outputs"]]
        enriched = dict(row)
        enriched.update({
            "p50": median(pooled_latencies),
            "p95": percentile(pooled_latencies, .95),
            "p99": percentile(pooled_latencies, .99),
            "requests": 176,
            "logical_cpu": lanes,
            "affinity_mask": 256 if lanes == 1 else 1360,
            "output_sha256": next(iter(output_hashes)),
            "artifact_identity": identities.pop(),
            "model_input_path": next(iter(model_bindings))[0],
            "model_input_bytes": next(iter(model_bindings))[1],
            "model_input_sha256": next(iter(model_bindings))[2],
            "latency_aggregation": "pooled-request-samples",
            "trial_aggregation": "median-for-non-latency-metrics",
            "model_load": median(data["modelLoadMs"] for data in trials),
            "session_init": median(data["sessionInitMs"] for data in trials),
            "first_p50": median(data["firstMs"] for data in trials),
            "first_p95": percentile([data["firstMs"] for data in trials], .95),
            "first_p99": percentile([data["firstMs"] for data in trials], .99),
            "managed_heap_peak_bytes": median(data["managedHeapPeakBytes"] for data in trials),
            "peak_controlled_bytes": median(data["controlledPeakBytes"] for data in trials)
            if all(data["controlledPeakBytes"] is not None for data in trials) else None,
            "sampled_peak_rss_bytes": median(data["processSampledPeakWorkingSetBytes"]
                                              for data in trials),
            "sampled_peak_private_bytes": median(data["processSampledPeakPrivateBytes"]
                                                  for data in trials),
            "peak_rss_bytes": median(data["peakWorkingSetBytes"] for data in trials),
            "peak_private_bytes": median(data["processPeakPrivateBytes"] for data in trials),
            "gpu_probe_status": statuses.pop(),
            "sampled_gpu_peak_mib": median(data["sampledGpuPeakMiB"] for data in trials)
            if all(data.get("sampledGpuPeakMiB") is not None for data in trials) else None,
        })
        check_profile_model_binding(enriched, inventory_profiles[f"ocr-{model}"], "simd-onnx")
        result.append(enriched)
    check(len({row["artifact_identity"] for row in result}) == 1,
          "ONNX benchmark artifact changed between configurations")
    write_csv(out / "onnx.csv", result)
    return result


def summarize_coverage(root, nonocr, extra, unsupported, ocr, repository, out):
    inventory = read_json(root / "coverage-inventory.json")
    check(inventory.get("schemaVersion") == SCHEMA_VERSION, "Unsupported coverage inventory schema")
    inventory_cases = inventory.get("profiles", [])
    expected_case_count = len(CASES)
    check(len(inventory_cases) == expected_case_count,
          f"Coverage inventory must contain {expected_case_count} benchmark cases")
    inventory_by_name = {item.get("name"): item for item in inventory_cases}
    check(len(inventory_by_name) == len(inventory_cases), "Duplicate coverage inventory case")
    check(all(item.get("status") == "present" and item.get("sha256") for item in inventory_cases),
          "Coverage inventory contains a missing or unhashed benchmark input")
    provenance_paths = [
        root / "ocr-paired" / "simd-provenance.json",
        root / "ocr-native" / "simd-provenance.json",
        root / "onnx" / "simd-provenance.json",
    ]
    provenance = [read_json(path) for path in provenance_paths]
    check(all(item.get("schemaVersion") == 1 for item in provenance),
          "Unsupported Simd provenance schema")
    corpus_path = root / "ocr-paired" / "corpus-provenance.json"
    corpus = read_json(corpus_path)
    check(corpus.get("schemaVersion") == 1 and corpus.get("mode") == "fixed-corpus",
          "Unsupported OCR corpus provenance")
    expected_corpus = {
        "rows": 176,
        "rows_sha256": "99cf28b03f8a98e28ee60325bc18201d926da18e04c5b4032ba10eeb5a96fe1b",
        "pixel_files": 176,
        "v5_dictionary_sha256": "d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b",
        "v6_dictionary_sha256": "2af150bab777d86fa1ce821f6a37eabea90f1bb99ab9c41f031262e892a747bc",
    }
    check(all(corpus.get(key) == value for key, value in expected_corpus.items()),
          "OCR corpus provenance drifted")
    check(file_sha256(root / "ocr-paired" / "data" / "rows.tsv") == expected_corpus["rows_sha256"],
          "OCR measurement corpus changed after preparation")
    check(file_sha256(root / "ocr-paired" / "dict.txt") == expected_corpus["v5_dictionary_sha256"],
          "OCR v5 measurement dictionary changed after preparation")
    check(file_sha256(root / "ocr-paired" / "dict-v6.txt") == expected_corpus["v6_dictionary_sha256"],
          "OCR v6 measurement dictionary changed after preparation")
    pinned = [{key: item.get(key) for key in ("mode", "commit", "simdOnnxCommit", "assemblies")}
              for item in provenance]
    check(all(item == pinned[0] for item in pinned), "Simd provenance drift between benchmark suites")
    cases = benchmark_cases()
    actual_nonocr = {row["profile"] for row in nonocr}
    actual_extra = {row["id"] for row in extra} | {row["id"] for row in unsupported}
    actual_ocr = {f"ocr-{row['model']}" for row in ocr}
    actual_by_suite = {
        "nonocr": actual_nonocr,
        "extra": actual_extra,
        "ocr-native": {name for name in actual_ocr if name in {"ocr-v3-en", "ocr-v3-zh", "ocr-v4"}},
        "ocr-paired": {name for name in actual_ocr if name in {"ocr-v5", "ocr-v6"}},
    }
    unsupported_ids = {row["id"] for row in unsupported}
    rendered_cases = []
    for item in cases:
        check(item["name"] in actual_by_suite[item["suite"]],
              f"Benchmark case did not produce a result: {item['name']}")
        profile_provenance = inventory_by_name.get(item["name"])
        check(profile_provenance is not None, f"Coverage inventory missing {item['name']}")
        for key in ("relative_path", "suite", "catalog_ids", "lanes"):
            check(profile_provenance.get(key) == item.get(key, [1, 4] if key == "lanes" else None),
                  f"Coverage inventory metadata drift for {item['name']}: {key}")
        rendered = dict(item)
        rendered.update({key: profile_provenance[key] for key in
                         ("path", "bytes", "sha256", "catalog_sha256", "hash_provenance")})
        rendered["execution"] = "unsupported" if item["name"] in unsupported_ids else "executed"
        rendered_cases.append(rendered)
    for suite, names in actual_by_suite.items():
        expected = {item["name"] for item in cases if item["suite"] == suite}
        check(names == expected,
              f"{suite} coverage changed: missing={sorted(expected - names)}, extra={sorted(names - expected)}")

    catalog_path = repository / "src/Maomi.LLM.Models/catalog.json"
    catalog = read_json(catalog_path)
    by_id = {entry["id"]: entry for entry in catalog}
    check(len(by_id) == len(catalog), "Catalog IDs must be unique")
    profile_by_catalog = defaultdict(list)
    for item in rendered_cases:
        for catalog_id in item["catalog_ids"]:
            check(catalog_id in by_id, f"Unknown catalog ID: {catalog_id}")
            profile_by_catalog[catalog_id].append(item["name"])

    entries = []
    by_kind = defaultdict(lambda: {"total": 0, "selected": 0, "not_selected": 0})
    for entry in catalog:
        profiles = sorted(profile_by_catalog.get(entry["id"], []))
        selected = bool(profiles)
        by_kind[entry["kind"]]["total"] += 1
        by_kind[entry["kind"]]["selected" if selected else "not_selected"] += 1
        entries.append({
            "id": entry["id"],
            "group": entry["group"],
            "kind": entry["kind"],
            "benchmark_profiles": profiles,
            "selected": selected,
        })
    case_counts = defaultdict(int)
    status_counts = defaultdict(int)
    for item in rendered_cases:
        case_counts[item["suite"]] += 1
        status_counts[item["execution"]] += 1
    coverage = {
        "schemaVersion": SCHEMA_VERSION,
        "scope": "All locally staged candidate profiles are exercised; catalog entries without local weights or production runners are recorded explicitly.",
        "format_coverage": inventory["summary"]["profiles_by_format"],
        "lane_policy": inventory["lane_policy"],
        "not_in_current_run": inventory["not_in_current_run"],
        "catalog": {
            "path": "src/Maomi.LLM.Models/catalog.json",
            "entries": len(entries),
            "by_kind": dict(sorted(by_kind.items())),
            "entries_detail": entries,
        },
        "benchmark_cases": {
            "count": len(rendered_cases),
            "by_suite": dict(sorted(case_counts.items())),
            "by_execution": dict(sorted(status_counts.items())),
            "cases": rendered_cases,
        },
        "input_inventory_sha256": hashlib.sha256(
            (root / "coverage-inventory.json").read_bytes()
        ).hexdigest(),
        "simd_provenance": provenance[0],
    }
    (out / "coverage.json").write_text(
        json.dumps(coverage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return coverage


def summarize_ocr_nodes(root, out):
    marker_path = root / "ocr-nodes" / "unsupported.json"
    groups_path = root / "ocr-nodes" / "groups.csv"
    marker = None
    if marker_path.exists():
        marker = read_json(marker_path)
        if marker == LEGACY_NODE_UNSUPPORTED:
            check(not groups_path.exists(),
                  "Legacy OCR node-profile marker cannot coexist with profile results")
            (out / "ocr-nodes-status.json").write_text(
                json.dumps(marker, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            return {
                "status": "unsupported",
                "reason": marker["reason"],
                "rows": [],
                "unsupported": [],
            }
        check(marker == SIMD_NODE_UNSUPPORTED,
              "Invalid Simd OCR node-profile unsupported marker")
        check(groups_path.exists(), "Maomi-only OCR node profile is missing results")
    check(groups_path.exists(), f"Missing OCR node profile results: {groups_path}")
    rows = read_csv(groups_path)
    engines = ("maomi",) if marker else ("maomi", "simd")
    expected = {(model, engine, trial) for model in ("v5", "v6")
                for engine in engines for trial in range(1, 5)}
    actual = {(row["model"], row["engine"], int(row["trial"])) for row in rows}
    check(len(rows) == len(expected) and actual == expected,
          "Incomplete or duplicate OCR node profiles")
    numeric = [key for key in rows[0]
               if key not in ("model", "engine", "trial")]
    result = []
    for model in ("v5", "v6"):
        for engine in engines:
            group = [row for row in rows if row["model"] == model and row["engine"] == engine]
            result.append({
                "model": model,
                "engine": engine,
                **{key: median(number(row, key) for row in group) for key in numeric},
            })
    write_csv(out / "ocr-nodes.csv", result)
    status = {
        "schemaVersion": 1,
        "status": "partial" if marker else "completed",
        "profiles": len(result),
        "completedEngines": list(engines),
        "unsupported": [marker] if marker else [],
    }
    (out / "ocr-nodes-status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "status": status["status"],
        "rows": result,
        "unsupported": status["unsupported"],
    }


def format_bytes(value):
    return f"{float(value) / MIB:.1f}"


def optional_mib(value):
    return "n/a" if value in (None, "") else format_bytes(value)


def report_table(nonocr, extra, ocr, onnx, nodes, quality, coverage, environment, out):
    slow = max(nonocr, key=lambda row: row["p50_ms_1"])
    load = max(nonocr, key=lambda row: row["load_ms_1"])
    memory = max(nonocr, key=lambda row: row["sampled_peak_rss_bytes_4"])
    scale = min((row for row in nonocr if row["profile"] != "jev-event"), key=lambda row: row["speedup"])
    gpu_values = [optional_number(row, key) for row, key in
                  ([(row, "sampled_gpu_peak_mib_4") for row in nonocr + extra] +
                   [(row, "sampled_gpu_peak_mib") for row in ocr] +
                   [(row, "sampled_gpu_peak_mib") for row in onnx])]
    available_gpu = [value for value in gpu_values if value is not None]
    gpu_summary = (f"GPU 峰值 {max(available_gpu):.1f} MiB；本报告只代表 CPU，不代表 CUDA/DirectML 性能。"
                   if available_gpu else "GPU 峰值不可用（未检测到可用 GPU 采样）；本报告只代表 CPU，不代表 CUDA/DirectML 性能。")
    catalog_kinds = coverage["catalog"]["by_kind"]
    ready = catalog_kinds.get("Ready", {})
    source = catalog_kinds.get("Source", {})
    reference = catalog_kinds.get("Reference", {})
    execution_counts = coverage["benchmark_cases"]["by_execution"]
    not_run = coverage["not_in_current_run"]
    missing_local = sum(item["local_weight_status"] != "present" for item in not_run)
    reference_only = sum(item["kind"] == "Reference" for item in not_run)
    user_excluded = sum(item["reason"]["code"] == "user-excluded-model-too-large" for item in not_run)
    profile_input_count = sum(len(row["inputs"]) for row in CASES)
    lines = [
        "# Maomi 全可运行模型性能、加载与资源基准", "",
        "## 执行结论", "",
        f"- 本次选择 `{len(CASES)}` 个本地候选 profile / `{profile_input_count}` 个实际输入：`{len(EXPECTED_NONOCR_PROFILES)}` 个核心非 OCR、`{len(EXPECTED_EXTRA_IDS)}` 个额外格式/图、`{len(EXPECTED_OCR_MODELS)}` 个 OCR；`{execution_counts.get('executed', 0)}` 个产出性能数据，`{execution_counts.get('unsupported', 0)}` 个保留明确不支持原因。",
        f"- catalog 共记录 Ready `{ready.get('total', 0)}`、Source `{source.get('total', 0)}`、Reference `{reference.get('total', 0)}`；`{ready.get('selected', 0) + source.get('selected', 0)}` 个生产目录项被 `{len(CASES)}` 个 profile 覆盖。",
        f"- 未进入执行矩阵的 `{len(not_run)}` 项均有逐项原因：`{user_excluded}` 项为用户明确排除（模型过大），`{missing_local}` 项缺少声明的本地权重，`{reference_only}` 项仅是研究 Reference。按约定不下载、不把研究源伪装成可执行性能。",
        "- GGUF、Safetensors、ONNX 均以 CPU 后端运行；每个配置使用新进程，1/4 路分别固定亲和，测试期间严格串行。",
        f"- {gpu_summary}",
        f"- 非 OCR 最慢热请求：`{slow['profile']}`，P50 `{slow['p50_ms_1']:.2f} ms`。",
        f"- 非 OCR 最高首次加载：`{load['profile']}`，`{load['load_ms_1']:.2f} ms`。",
        f"- 非 OCR 最大四路外部采样 RSS 峰值：`{memory['profile']}`，`{format_bytes(memory['sampled_peak_rss_bytes_4'])} MiB`。",
        f"- 非事件模型最低四路吞吐倍率：`{scale['profile']}`，`{scale['speedup']:.2f}×`，优先检查调度或共享状态争用。",
        "", "## OCR 与 SimdPaddleOCR", "",
        "| 模型 | 引擎 | 模型读取 1路 ms | 会话初始化 1路 ms | 就绪总耗时 1路 ms | 首请求 P50/P95/P99 ms | 热 P50/P95/P99 1路 | 热 P50/P95/P99 4路 | 1/4路 lines/s | CPU ms/行 4路 | 分配/行 4路 | 托管堆峰值 MiB 4路 | 受控峰值 MiB 4路 | 采样 RSS MiB 4路 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in ("v3-en", "v3-zh", "v4", "v5", "v6"):
        model_rows = [row for row in ocr if row["model"] == model]
        for engine in sorted({row["engine"] for row in model_rows}, key=lambda item: item != "maomi"):
            one = next(row for row in model_rows if row["engine"] == engine and row["lanes"] == 1)
            four = next(row for row in model_rows if row["engine"] == engine and row["lanes"] == 4)
            lines.append(
                f"| {model} | {engine} | {one['model_load']:.2f} | {one['session_init']:.2f} | "
                f"{one['load']:.2f} | "
                f"{one['first_p50']:.2f}/{one['first_p95']:.2f}/{one['first_p99']:.2f} | "
                f"{one['p50']:.2f}/{one['p95']:.2f}/{one['p99']:.2f} | "
                f"{four['p50']:.2f}/{four['p95']:.2f}/{four['p99']:.2f} | "
                f"{one['rate']:.2f}/{four['rate']:.2f} | {four['cpu_ms_request']:.2f} | "
                f"{four['alloc_bytes_request'] / 1024:.2f} KiB | "
                f"{four['managed_heap_peak_bytes'] / MIB:.1f} | "
                f"{optional_mib(four['peak_controlled_bytes'])} | "
                f"{four['sampled_peak_rss_bytes'] / MIB:.1f} |"
            )
    for item in quality:
        model_rows = [row for row in ocr if row["model"] == item["model"]]
        maomi = next(row for row in model_rows if row["engine"] == "maomi" and row["lanes"] == 4)
        simd = next(row for row in model_rows if row["engine"] == "simd" and row["lanes"] == 4)
        gap = 100 * (maomi["rate"] - simd["rate"]) / simd["rate"]
        direction = "快" if gap > 0 else "慢" if gap < 0 else "持平"
        lines.append(
            f"- **{item['model']}**：Maomi 四路较 Simd {direction} `{abs(gap):.1f}%`，文字严格匹配 "
            f"`{item['text_matches']}/{item['lines']}`，最大分数差 `{item['max_score_delta']:.3g}`。"
        )
    lines.extend([
        "- v5 与 v6 都必须独立判断，不能只把四路差距归因于 v6。",
        "", "## 非 OCR 模型", "",
        "| 配置 | 格式 | 模型读取 1路 ms | 会话初始化 1路 ms | 就绪总耗时 1路 ms | 首请求 ms | P50/P95/P99 1路 | P50/P95/P99 4路 | 4路 req/s | 4路倍率 | CPU ms/请求 4路 | 托管堆峰值 MiB 4路 | 受控峰值 MiB 4路 | 采样 RSS MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in nonocr:
        lines.append(
            f"| {row['profile']} | {row['format']} | {row['model_load_ms_1']:.2f} | "
            f"{row['session_init_ms_1']:.2f} | {row['load_ms_1']:.2f} | {row['first_ms_1']:.2f} | "
            f"{row['p50_ms_1']:.2f}/{row['p95_ms_1']:.2f}/{row['p99_ms_1']:.2f} | "
            f"{row['p50_ms_4']:.2f}/{row['p95_ms_4']:.2f}/{row['p99_ms_4']:.2f} | "
            f"{row['rate_4']:.2f} | {row['speedup']:.2f}× | {row['cpu_ms_request_4']:.2f} | "
            f"{row['managed_heap_peak_bytes_4'] / MIB:.1f} | "
            f"{optional_mib(row['peak_controlled_bytes_4'])} | "
            f"{row['sampled_peak_rss_bytes_4'] / MIB:.1f} |"
        )
    lines.extend([
        "", "## 额外格式与 ONNX", "",
        "| 配置 | 类型 | 格式 | 模型读取 1路 ms | 会话初始化 1路 ms | 就绪总耗时 1路 ms | 首请求 1路 ms | P50 1路 | P50 4路 | 4路速率 | 4路倍率 | 托管堆峰值 MiB 4路 | 受控峰值 MiB 4路 | 采样 RSS MiB |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in extra:
        lines.append(
            f"| {row['id']} | {row['kind']} | {row['format']} | {row['model_load_ms_1']:.2f} | "
            f"{row['session_init_ms_1']:.2f} | {row['load_ms_1']:.2f} | "
            f"{row['first_ms_1']:.2f} | {row['p50_ms_1']:.2f} | {row['p50_ms_4']:.2f} | "
            f"{row['rate_4']:.2f} | {row['speedup']:.2f}× | "
            f"{row['managed_heap_peak_bytes_4'] / MIB:.1f} | "
            f"{optional_mib(row['peak_controlled_bytes_4'])} | "
            f"{row['sampled_peak_rss_bytes_4'] / MIB:.1f} |"
        )
    lines.extend([
        "", "### OCR ONNX 执行路径", "",
        "| 模型 | 引擎 | 路数 | 模型读取 ms | 会话初始化 ms | 首请求 P50/P95/P99 ms | 热 P50/P95/P99 ms | 速率 lines/s | CPU ms/行 | 分配/行 | 托管堆峰值 MiB | 受控峰值 MiB | 采样 RSS MiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in onnx:
        lines.append(
            f"| {row['model']} | {row['engine']} | {row['lanes']} | "
            f"{float(row['model_load']):.2f} | {float(row['session_init']):.2f} | "
            f"{float(row['first_p50']):.2f}/{float(row['first_p95']):.2f}/{float(row['first_p99']):.2f} | "
            f"{float(row['p50']):.2f}/{float(row['p95']):.2f}/{float(row['p99']):.2f} | "
            f"{float(row['rate']):.2f} | {float(row['cpu_ms']):.2f} | "
            f"{float(row['alloc_bytes']) / 1024:.2f} KiB | "
            f"{float(row['managed_heap_peak_bytes']) / MIB:.1f} | "
            f"{optional_mib(row['peak_controlled_bytes'])} | "
            f"{float(row['sampled_peak_rss_bytes']) / MIB:.1f} |"
        )
    lines.extend(["", "### OCR 节点耗时（单路，48 行重复测量）", ""])
    if nodes["rows"]:
        lines.extend([
            "| 模型 | 引擎 | 总耗时 ms | stem | depthwise | pointwise | horizontal | projection | Preprocess | Snapshot | Rent/Return clear | outside |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in nodes["rows"]:
            clear = row.get("RentClear", 0) + row.get("ReturnClear", 0)
            lines.append(
                f"| {row['model']} | {row['engine']} | {row['total']:.3f} | {row.get('stem', 0):.3f} | "
                f"{row.get('depthwise', 0):.3f} | {row.get('pointwise', 0):.3f} | "
                f"{row.get('horizontal', 0):.3f} | {row['projection']:.3f} | "
                f"{row.get('Preprocess', 0):.3f} | {row.get('Snapshot', 0):.3f} | "
                f"{clear:.3f} | {row.get('outside', 0):.3f} |"
            )
        for item in nodes["unsupported"]:
            lines.append(
                f"- `{item['engine']}` 节点数据为 `unsupported`：{item['reason']}"
            )
    else:
        lines.append(f"- 节点剖析未运行：{nodes['reason']}")
    lines.extend([
        "", "## 瓶颈排序", "",
        "1. OCR v5/v6：优先减少 CTC projection、Top1/分数计算和 sequence 数据布局的重复遍历；四路必须继续使用 dedicated worker。",
        "2. 四路缩放低于 3× 的配置：分别剖析 CPU 调度、缓存争用和共享状态锁，避免把线程池饥饿误判为模型算力不足。",
        "3. Safetensors/GGUF/ONNX 加载：加载 CPU、托管分配、RSS 增量和文件大小必须结合，不能为了速度关闭完整性校验。",
        "4. 卷积访存与工作区：只有在节点 profile 证明热点且 A/B 保持输出哈希稳定时才保留微内核改动。",
        "5. GPU：当前不运行 GPU 后端；若后续加入 GPU，需要单独报告显存、H2D/D2H 和执行提供程序，不与 CPU 表混用。",
        "", "## 环境与口径", "",
        f"- 基线提交：`{environment['commit']}`；运行时：`.NET {environment.get('dotnet', 'unknown')}`。",
        f"- OS：`{environment.get('os', platform.platform())}`；CPU：`{environment.get('cpu', 'recorded by runner')}`。",
        f"- 模型根：`{environment.get('modelRoot', 'runner input')}`；测试未重新下载权重。",
        "- `load` 包含模型读取、验证、解析和所有 benchmark 会话/运行器初始化；所有运行套件另列模型读取与会话初始化阶段并强制两者求和等于 `load`；`first` 是新进程首次请求；热数据从后续请求计时。",
        "- 托管堆峰值是负载前、加载后、首请求后和热测边界的 `GC.GetTotalMemory(false)` 采样最大值，与 `GC` 累积分配量、受控预算、RSS/private 不是同一指标。",
        "- 受控峰值是 Maomi `MemoryBudget.HighWaterBytes`；Simd 不公开等价预算故为 `n/a`，绝不以进程 RSS 回填。进程报告的 `peakWorkingSetBytes` 只代表进程 RSS 峰值。",
        "- 每个 `(配置, 路数)` 是独立进程；P50/P95/P99 来自逐请求样本，OCR 跨 trial 样本 pooled 聚合；采样 RSS/private/GPU 是 50/500 ms 外部峰值，不是连续绝对峰值；GPU 不可用时值为 `null`，不是 0。",
        "- 商业收费模型已按约定从盘点、执行、评分与报告中排除。",
        "", "## 数据文件", "",
        f"- `nonocr.csv`：`{len(nonocr)}` 个核心配置的加载、首请求、热推理、CPU、分配与内存。",
        "- `extra.csv`：额外 Safetensors、GGUF、ONNX 覆盖；本轮额外格式 profile 全部成功执行。",
        "- `ocr.csv` / `ocr-quality.csv`：五个 OCR 版本和同机 Simd 对比。",
        "- `onnx.csv`：v5/v6 的 Simd、ONNX 和 aligned 路径。",
        f"- `coverage.json`：目录全量 Ready/Source/Reference 状态、`{profile_input_count}` 个实际输入和全部未执行原因。",
        "- `ocr-nodes.csv` / `ocr-nodes-status.json`：Maomi 节点耗时，以及 pinned Simd 未插桩状态。",
        "- `environment.json`：硬件、运行时、源码标识和口径。",
        "",
    ])
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")


def source_environment(nonocr_environment, repository, root, report_output, staging_output):
    result = dict(nonocr_environment)
    start_path = root / "source-identity-start.json"
    end_path = root / "source-identity-end.json"
    check(start_path.is_file() and end_path.is_file(),
          "Missing pre/post benchmark source identity manifests")
    start = read_json(start_path)
    end = read_json(end_path)
    for key in ("commit", "worktree_patch_sha256", "benchmark_source_id", "dirty"):
        check(start.get(key) == end.get(key), f"Benchmark source identity drifted for {key}")
    check(result.get("commit") == start["commit"], "Non-OCR environment commit changed")
    result["commit"] = start["commit"]
    result["worktree_patch_sha256"] = start["worktree_patch_sha256"]
    result["benchmark_source_id"] = start["benchmark_source_id"]
    result["source_identity_start"] = start
    result["source_identity_end"] = end
    result["os"] = platform.platform()
    return result


def write_contract_and_provenance(root, out, inventory, environment, nonocr, extra, ocr, onnx):
    input_groups = {"maomi": [], "simd_onnx": []}
    for profile in inventory["profiles"]:
        for source in profile["inputs"]:
            keys = ("role", "engine", "relative_path", "resolved_path", "path", "format",
                    "bytes", "sha256", "source_lineage", "source_catalog_ids", "catalog_match")
            rendered = {key: source[key] for key in keys}
            rendered["profile"] = profile["name"]
            rendered["suite"] = profile["suite"]
            destination = "simd_onnx" if source["engine"] == "simd" else "maomi"
            input_groups[destination].append(rendered)
    simd_paths = [
        root / "ocr-paired" / "simd-provenance.json",
        root / "ocr-native" / "simd-provenance.json",
        root / "onnx" / "simd-provenance.json",
    ]
    simd = [read_json(path) for path in simd_paths]
    provenance = {
        "schemaVersion": SCHEMA_VERSION,
        "benchmark_source": {
            key: environment[key]
            for key in ("commit", "worktree_patch_sha256", "benchmark_source_id", "dotnet", "os", "cpu",
                        "physicalMemoryBytes", "gpu", "modelRoot", "affinity", "tieredCompilation", "backend",
                        "pageCachePolicy")
            if key in environment
        },
        "input_inventory_sha256": file_sha256(root / "coverage-inventory.json"),
        "model_inputs": input_groups,
        "process_artifact_identities": sorted({
            row[key]
            for rows, key in (
                (nonocr, "benchmark_artifact_identity"),
                (extra, "benchmark_artifact_identity"),
                (ocr, "artifact_identity"),
                (onnx, "artifact_identity"),
            )
            for row in rows
            if row.get(key)
        }),
        "source_identity_start": environment["source_identity_start"],
        "source_identity_end": environment["source_identity_end"],
        "simd": simd[0],
        "simd_provenance_copies": [str(path.relative_to(root)) for path in simd_paths],
        "ocr_corpus": read_json(root / "ocr-paired" / "corpus-provenance.json"),
        "metrics_contract_sha256": canonical_sha256(inventory["metrics_contract"]),
    }
    (out / "metrics-contract.json").write_text(
        json.dumps(inventory["metrics_contract"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copyfile(root / "coverage-inventory.json", out / "coverage-inventory.json")


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: summarize-final.py BENCHMARK_ROOT REPORT_OUTPUT")
    root, out = map(Path, sys.argv[1:])
    repository = Path(__file__).resolve().parents[2]
    allowed_reports = repository / "docs/benchmarks"
    check(path_under(allowed_reports, out, strict=True),
          f"Report output must stay under {allowed_reports}: {out}")
    check(not out.exists(), f"Choose a fresh report directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.tmp-", dir=out.parent))
    try:
        inventory = load_inventory(root, repository)
        nonocr, raw_environment = summarize_nonocr(root, staging, inventory)
        extra, unsupported = summarize_extra(root, staging, inventory)
        ocr, quality = summarize_ocr(root, staging, inventory)
        onnx = summarize_onnx(root, staging, inventory)
        nodes = summarize_ocr_nodes(root, staging)
        coverage = summarize_coverage(root, nonocr, extra, unsupported, ocr, repository, staging)
        environment = source_environment(raw_environment, repository, root, out, staging)
        (staging / "environment.json").write_text(
            json.dumps(environment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        write_contract_and_provenance(root, staging, inventory, environment,
                                      nonocr, extra, ocr, onnx)
        report_table(nonocr, extra, ocr, onnx, nodes, quality, coverage, environment, staging)
        os.replace(staging, out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(f"PASS nonocr={len(nonocr)} extra={len(extra) + len(unsupported)} ocr={len(ocr)} "
          f"onnx={len(onnx)} nodes={nodes['status']} selected_cases={coverage['benchmark_cases']['count']}")


if __name__ == "__main__":
    main()
