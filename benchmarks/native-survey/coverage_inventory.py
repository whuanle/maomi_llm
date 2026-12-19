#!/usr/bin/env python3
"""Build a deterministic inventory of benchmark profiles and catalog coverage."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


SCHEMA_VERSION = 2
WEIGHT_SUFFIXES = {".bin", ".gguf", ".onnx", ".pdiparams", ".pth", ".safetensors"}
CATALOG_ROOT_OVERRIDES = {
    "jevos-v4-q4": Path("jevos-v4"),
    "pp-ocrv4-rec": Path("_engine-baseline"),
}
AFFINITY_MASKS = {"1": 256, "4": 1360}


def model_input(role, relative_path, *, engine="maomi", source_lineage="catalog-source",
                source_catalog_ids=()):
    return {
        "role": role,
        "engine": engine,
        "relative_path": relative_path,
        "source_lineage": source_lineage,
        "source_catalog_ids": list(source_catalog_ids),
    }


def case(name, suite, catalog_id, relative_path, group, *, catalog_ids=(), inputs=(),
         primary_lineage="catalog-source"):
    selected_ids = list(catalog_ids or ((catalog_id,) if catalog_id else ()))
    selected_inputs = list(inputs) or [model_input(
        "primary", relative_path,
        source_lineage=primary_lineage if selected_ids else "uncataloged-local-input",
        source_catalog_ids=((selected_ids[0],) if selected_ids else ()),
    )]
    return {
        "name": name,
        "suite": suite,
        "catalog_ids": selected_ids,
        "relative_path": relative_path,
        "group": group,
        "inputs": selected_inputs,
    }


def benchmark_cases():
    core = [
        case("Plamo", "nonocr", "plamo-3-translate-0.8b", "plamo-3-translate-0.8b/maomi-plamo-bf16/reference-v2-contextual-decoder/model.safetensors", "Translation", primary_lineage="derived-conversion"),
        case("Hunyuan", "nonocr", "hy-mt3-1.8b", "hy-mt3-1.8b/maomi-hunyuan-bf16/model.safetensors", "Translation", primary_lineage="derived-conversion"),
        case("m2m100-418m", "nonocr", "m2m100-418m", "m2m100-418m/maomi-m2m100-f32/model.safetensors", "Translation", primary_lineage="derived-conversion"),
        case("small100", "nonocr", "small100", "small100/maomi-m2m100-f32/model.safetensors", "Translation", primary_lineage="derived-conversion"),
        case("jevembed-kalm-mini", "nonocr", "jevembed-kalm-mini", "jevembed-kalm-mini/maomi/jevembed-f32.gguf", "Embedding", primary_lineage="derived-conversion"),
        case("jevembed-qwen3-0.6b", "nonocr", "jevembed-qwen3-0.6b", "jevembed-qwen3-0.6b/maomi/jevembed-f32.gguf", "Embedding", primary_lineage="derived-conversion"),
        case("jevos-v4", "nonocr", "jevos-v4", "jevos-v4/jevos-v4-q8_0.gguf", "Decision"),
        case("jevos-v5", "nonocr", "jevos-v5", "jevos-v5/jevos-v5-q8_0.gguf", "Decision"),
        case("marian-q8_0", "nonocr", "opus-mt-en-zh", "opus-mt-en-zh/gguf/maomi-marian-en-zh-q8_0.gguf", "Translation", primary_lineage="derived-conversion"),
        case("marian-f16", "nonocr", "opus-mt-en-zh", "opus-mt-en-zh/gguf/maomi-marian-en-zh-f16.gguf", "Translation", primary_lineage="derived-conversion"),
        case("marian-f32", "nonocr", "opus-mt-en-zh", "opus-mt-en-zh/gguf/maomi-marian-en-zh-f32.gguf", "Translation", primary_lineage="derived-conversion"),
        case("minilm-q8_0", "nonocr", "minilm-l6-v2", "minilm-l6-v2/minilm-l6-v2-q8_0.gguf", "Embedding", primary_lineage="derived-conversion"),
        case("minilm-f16", "nonocr", "minilm-l6-v2", "minilm-l6-v2/minilm-l6-v2-f16.gguf", "Embedding", primary_lineage="derived-conversion"),
        case("minilm-f32", "nonocr", "minilm-l6-v2", "minilm-l6-v2/minilm-l6-v2-f32.gguf", "Embedding", primary_lineage="derived-conversion"),
        case("minilm-safe", "nonocr", "minilm-l6-v2", "{repo}/artifacts/models/embedding/model.safetensors", "Embedding"),
        case("bge-small-en-v1.5", "nonocr", "bge-small-en-v1.5", "bge-small-en-v1.5/model.safetensors", "Embedding"),
        case("bge-small-zh-v1.5", "nonocr", "bge-small-zh-v1.5", "bge-small-zh-v1.5/model.safetensors", "Embedding"),
        case("e5-small-v2", "nonocr", "e5-small-v2", "e5-small-v2/model.safetensors", "Embedding"),
        case("gte-small", "nonocr", "gte-small", "gte-small/model.safetensors", "Embedding"),
        case("granite-embedding-small-english-r2", "nonocr", "granite-embedding-small-english-r2", "granite-embedding-small-english-r2/model.safetensors", "Embedding"),
        case("all-mpnet-base-v2", "nonocr", "all-mpnet-base-v2", "all-mpnet-base-v2/model.safetensors", "Embedding"),
        case("multilingual-e5-small", "nonocr", "multilingual-e5-small", "multilingual-e5-small/model.safetensors", "Embedding"),
        case("paraphrase-multilingual-MiniLM-L12-v2", "nonocr", "paraphrase-multilingual-MiniLM-L12-v2", "paraphrase-multilingual-MiniLM-L12-v2/model.safetensors", "Embedding"),
        case("nomic-embed-text-v1.5", "nonocr", "nomic-embed-text-v1.5", "nomic-embed-text-v1.5/model.safetensors", "Embedding"),
        case("verdict-small-gguf", "nonocr", "verdict-small", "verdict-small/verdict-small-maomi-f32.gguf", "Decision", primary_lineage="derived-conversion"),
        case("verdict-small-safe", "nonocr", "verdict-small", "verdict-small/model.safetensors", "Decision"),
        case("watt-flash-0.1-gguf", "nonocr", "watt-flash-0.1", "watt-flash-0.1/watt-flash-0.1-maomi-f32.gguf", "Decision", primary_lineage="derived-conversion"),
        case("watt-flash-0.1-safe", "nonocr", "watt-flash-0.1", "watt-flash-0.1/model.safetensors", "Decision"),
        case("jev-event", "nonocr", "maomi-jev-reference", "maomi-jev-reference/maomi-jev-reference.gguf", "Decision"),
    ]
    extra = [
        case("jevembed-kalm-mini-safe", "extra", "jevembed-kalm-mini", "jevembed-kalm-mini/model.safetensors", "Embedding"),
        case("jevembed-qwen3-0.6b-safe", "extra", "jevembed-qwen3-0.6b", "jevembed-qwen3-0.6b/model.safetensors", "Embedding"),
        case("jevos-v4-q4_k_m", "extra", "jevos-v4-q4", "jevos-v4/jevos-v4-q4_k_m.gguf", "Decision"),
        case("doctr-crnn-mobilenet-v3-small", "extra", None, "doctr-crnn-mobilenet-v3-small/original.onnx", "OCR"),
        case("ppocrv3-en-original", "extra", "pp-ocrv3-rec-en", "pp-ocrv3-rec-en/original.onnx", "OCR"),
        case("ppocrv3-en-static", "extra", "pp-ocrv3-rec-en", "pp-ocrv3-rec-en/static-48x320.onnx", "OCR", primary_lineage="derived-conversion"),
        case("ppocrv3-zh-original", "extra", "pp-ocrv3-rec-zh", "pp-ocrv3-rec-zh/original.onnx", "OCR"),
        case("ppocrv3-zh-static", "extra", "pp-ocrv3-rec-zh", "pp-ocrv3-rec-zh/static-48x320.onnx", "OCR", primary_lineage="derived-conversion"),
        case("ppocrv4-det", "extra", None, "_engine-baseline/pp-ocrv4/ch_PP-OCRv4_det_infer.onnx", "OCR"),
        case("ppocrv4-rec", "extra", "pp-ocrv4-rec", "_engine-baseline/pp-ocrv4/ch_PP-OCRv4_rec_infer.onnx", "OCR"),
        case("ppocrv5-original", "extra", "pp-ocrv5-mobile-rec-onnx", "pp-ocrv5-mobile-rec-onnx/original.onnx", "OCR"),
        case("ppocrv5-static", "extra", "pp-ocrv5-mobile-rec-onnx", "pp-ocrv5-mobile-rec-onnx/static-48x320.onnx", "OCR", primary_lineage="derived-conversion"),
    ]
    ocr = [
        case("ocr-v3-en", "ocr-native", "pp-ocrv3-rec-en", "pp-ocrv3-rec-en/model-f32.gguf", "OCR",
             inputs=(model_input("maomi-gguf", "pp-ocrv3-rec-en/model-f32.gguf",
                                 source_lineage="derived-conversion", source_catalog_ids=("pp-ocrv3-rec-en",)),)),
        case("ocr-v3-zh", "ocr-native", "pp-ocrv3-rec-zh", "pp-ocrv3-rec-zh/model-f32.gguf", "OCR",
             inputs=(model_input("maomi-gguf", "pp-ocrv3-rec-zh/model-f32.gguf",
                                 source_lineage="derived-conversion", source_catalog_ids=("pp-ocrv3-rec-zh",)),)),
        case("ocr-v4", "ocr-native", "pp-ocrv4-rec", "_engine-baseline/pp-ocrv4/rec-f32.gguf", "OCR",
             inputs=(model_input("maomi-gguf", "_engine-baseline/pp-ocrv4/rec-f32.gguf",
                                 source_lineage="derived-conversion", source_catalog_ids=("pp-ocrv4-rec",)),)),
        case("ocr-v5", "ocr-paired", "pp-ocrv5-mobile-rec-onnx", "{v5}/model-f32.gguf", "OCR",
             inputs=(
                 model_input("maomi-gguf", "{v5}/model-f32.gguf", source_lineage="derived-conversion",
                             source_catalog_ids=("pp-ocrv5-mobile-rec-onnx",)),
                 model_input("simd-onnx", "{v5}/original.onnx", engine="simd",
                             source_catalog_ids=("pp-ocrv5-mobile-rec-onnx",)),
             )),
        case("ocr-v6", "ocr-paired", "pp-ocrv6-tiny-rec", "{v6}/model-f32.gguf", "OCR",
             inputs=(
                 model_input("maomi-gguf", "{v6}/model-f32.gguf", source_lineage="derived-conversion",
                             source_catalog_ids=("pp-ocrv6-tiny-rec",)),
                 model_input("simd-onnx", "{v6}/original.onnx", engine="simd",
                             source_catalog_ids=("pp-ocrv6-tiny-rec",)),
             )),
    ]
    cases = core + extra + ocr
    if len({item["name"] for item in cases}) != len(cases):
        raise AssertionError("Benchmark profile names must be unique")
    if not all((core, extra, ocr)):
        raise AssertionError("Benchmark profile suites must not be empty")
    return cases


def resolve_relative_path(relative_path, model_root, repository, v5, v6):
    replacements = {"{repo}": repository, "{v5}": v5, "{v6}": v6}
    for token, replacement in replacements.items():
        if relative_path.startswith(token):
            if replacement is None:
                return None
            return (replacement / relative_path[len(token):].lstrip("/\\")).resolve()
    return (model_root / relative_path).resolve()


def resolve_case_path(case_row, model_root, repository, v5, v6):
    return resolve_relative_path(case_row["relative_path"], model_root, repository, v5, v6)


def display_path(path, model_root, repository):
    if path is None:
        return None
    for prefix, label in ((model_root, "models"), (repository, "repo")):
        try:
            return f"{label}/{path.relative_to(prefix).as_posix()}"
        except ValueError:
            pass
    return str(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def format_name(path):
    return {
        ".gguf": "GGUF",
        ".onnx": "ONNX",
        ".safetensors": "Safetensors",
    }.get(path.suffix.lower(), path.suffix.lower().removeprefix("."))


def catalog_roots(entry, model_root):
    roots = [model_root / entry["id"], model_root]
    override = CATALOG_ROOT_OVERRIDES.get(entry["id"])
    if override is not None:
        roots.insert(0, model_root / override)
    return roots


def catalog_files(entry, model_root):
    roots = catalog_roots(entry, model_root)
    result = []
    for item in entry["files"]:
        relative = Path(item["path"])
        found = next((root / relative for root in roots if (root / relative).is_file()), None)
        result.append({
            "path": item["path"],
            "expected_bytes": item.get("bytes"),
            "expected_sha256": item.get("sha256"),
            "present": found is not None,
            "resolved_path": str(found.resolve()) if found else None,
            "actual_bytes": found.stat().st_size if found else None,
        })
    return result


def catalog_match(input_row, by_id):
    if input_row["status"] == "missing-input":
        return {"status": "missing-input", "reason": "Resolved benchmark input is not present."}
    if not input_row["source_catalog_ids"]:
        return {
            "status": "uncataloged-local-input",
            "reason": "The benchmark input intentionally has no catalog source entry.",
        }
    if input_row["source_lineage"] == "derived-conversion":
        return {
            "status": "derived-conversion",
            "source_catalog_ids": input_row["source_catalog_ids"],
            "reason": "Maomi benchmark artifact is derived from the catalog source and is not a catalog file.",
        }
    actual_hash = input_row.get("sha256")
    for catalog_id in input_row["source_catalog_ids"]:
        for source in by_id[catalog_id]["files"]:
            if actual_hash and source.get("sha256") == actual_hash:
                return {
                    "status": "matched-catalog-sha256",
                    "catalog_id": catalog_id,
                    "catalog_path": source["path"],
                    "reason": "Input bytes match the catalog source by SHA-256.",
                }
    return {
        "status": "unmatched-catalog-source",
        "source_catalog_ids": input_row["source_catalog_ids"],
        "reason": "Input hash is absent or does not match any declared catalog source file.",
    }


def metrics_contract():
    return {
        "schemaVersion": SCHEMA_VERSION,
        "backend": "cpu",
        "request_samples": {
            "rule": "Each measured request contributes one latency sample; aggregate CSV rows preserve the original request count.",
            "nonocr": "100 requests per lane after warmup, except jev-event uses 4096 requests per lane.",
            "extra": "At least 100 requests per lane; the exact count comes from the process report.",
            "ocr": "176 OCR lines per trial and lane configuration; final percentiles pool request samples across trials.",
            "onnx": "176 OCR lines per trial and lane configuration; final percentiles pool request samples across trials.",
        },
        "timing": {
            "load": "Fresh-process model read, validation, parse and benchmark session/runtime initialization, milliseconds.",
            "phases": "All supported suites expose model/session phase milliseconds whose sum equals the complete load time.",
            "first": "First model request after loading, milliseconds.",
            "hot": "Subsequent request samples; report P50/P95/P99 and aggregate throughput.",
        },
        "cpu": {
            "load_and_first": "Process CPU delta in milliseconds for each phase.",
            "hot": "Process CPU delta divided by measured request count.",
        },
        "managed_allocation": {
            "load_and_first": "GC total-allocation delta for each phase.",
            "hot": "GC total-allocation delta divided by measured request count.",
        },
        "memory": {
            "controlled": "Runtime MemoryBudget.HighWaterBytes for Maomi-controlled loaders; null for Simd, and never inferred from process memory.",
            "process_counter": "peakWorkingSetBytes is the process-reported RSS peak; it is process memory, not controlled allocation.",
            "rss": "Maximum working-set bytes observed by an external 50 ms process sampler; it is not a continuous peak counter.",
            "private": "Maximum private-memory bytes observed by an external 50 ms process sampler; it is not a continuous peak counter.",
            "managed_heap": "Maximum of in-process GC.GetTotalMemory(false) samples across load, first request and measured work; not a continuous heap or allocation counter.",
            "phase_deltas": "In-process working-set/private samples around load and first request.",
            "legacy_policy": "OCR artifacts without controlledPeakBytes fail validation; no fallback to peak or process RSS is permitted.",
        },
        "gpu": {
            "value_unit": "MiB",
            "unavailable_value": None,
            "probe_status": "Always retained separately; unavailable and no sample never mean zero.",
        },
        "output": {
            "validation": "Every measured output must remain stable across requests and trials.",
            "hash": "Deterministic SHA-256 of the canonical output representation when the process did not provide one.",
        },
        "provenance": {
            "source": "Git commit plus tracked/untracked worktree identity captured before and after the serialized suite.",
            "inputs": "Resolved path, display path, bytes, SHA-256, engine role and catalog lineage per benchmark input.",
            "simd": "Pinned source/submodule commit and assembly provenance from the benchmark runner.",
            "artifacts": "SHA-256 identity of the benchmark executable, managed Runtime assemblies and pinned Simd assemblies, checked before/after every process.",
        },
    }


def unmapped_reason(entry, files):
    if entry["id"] == "index-translate-2b":
        return {
            "code": "user-excluded-model-too-large",
            "detail": "用户明确排除（模型过大）；本轮基准不加载或执行。",
        }
    if entry["kind"] == "Reference":
        return {
            "code": "reference-only",
            "detail": "Reference/research model is catalogued but no production benchmark runner is selected.",
        }
    if entry["id"].startswith("pp-ocrv6-tiny-rec-"):
        return {
            "code": "alternate-derived-format-not-selected",
            "detail": "The v6 benchmark pins the source ONNX lineage and one Maomi-derived GGUF; this alternate catalog artifact is excluded.",
        }
    if entry["kind"] == "Source":
        return {
            "code": "source-model-not-selected",
            "detail": "Source/development catalog entry is outside the current executable profile matrix.",
        }
    if not any(row["present"] for row in files if Path(row["path"]).suffix.lower() in WEIGHT_SUFFIXES):
        return {
            "code": "local-weight-missing",
            "detail": "The ready catalog entry has no expected local weight and is not runnable in this matrix.",
        }
    return {
        "code": "ready-entry-not-selected",
        "detail": "The ready catalog entry has a local weight but is outside the selected profile matrix.",
    }


def main():
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=repository / "src/Maomi.LLM.Models/catalog.json")
    parser.add_argument("--models", type=Path, default=Path(r"G:\models\maomi-bench"))
    parser.add_argument("--v5", type=Path)
    parser.add_argument("--v6", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--hash", action="store_true", help="Hash every present benchmark weight.")
    args = parser.parse_args()
    model_root = args.models.resolve()
    v5 = args.v5.resolve() if args.v5 else None
    v6 = args.v6.resolve() if args.v6 else None
    catalog = json.loads(args.catalog.read_text(encoding="utf-8-sig"))
    by_id = {entry["id"]: entry for entry in catalog}
    if len(by_id) != len(catalog):
        raise ValueError("Catalog IDs must be unique")
    cases = benchmark_cases()
    profile_ids = {catalog_id for item in cases for catalog_id in item["catalog_ids"]}
    source_ids = {catalog_id for item in cases for source in item["inputs"]
                  for catalog_id in source["source_catalog_ids"]}
    unknown_ids = (profile_ids | source_ids) - set(by_id)
    if unknown_ids:
        raise ValueError(f"Unknown catalog IDs: {sorted(unknown_ids)}")
    if any("oxr" in text.lower() for item in cases
           for text in [item["name"], item["relative_path"], *item["catalog_ids"],
                        *(source["relative_path"] for source in item["inputs"]) ]):
        raise ValueError("Commercial OCR exclusions must not enter benchmark coverage")
    if any("oxr" in entry["id"].lower() for entry in catalog):
        raise ValueError("Commercial OCR entries must be removed from the catalog")

    mapped = defaultdict(list)
    rendered_cases = []
    profile_formats = defaultdict(set)
    format_counts = Counter()
    lineage_counts = Counter()
    input_status_counts = Counter()
    for item in cases:
        rendered_inputs = []
        for source in item["inputs"]:
            path = resolve_relative_path(source["relative_path"], model_root, repository, v5, v6)
            rendered = dict(source)
            rendered["resolved_path"] = str(path) if path else None
            rendered["path"] = display_path(path, model_root, repository)
            rendered["format"] = format_name(path) if path else None
            rendered["status"] = "present" if path and path.is_file() else "missing-input"
            if path and path.is_file():
                rendered["bytes"] = path.stat().st_size
                rendered["sha256"] = sha256(path) if args.hash else None
            rendered["catalog_match"] = catalog_match(rendered, by_id)
            input_status_counts[rendered["status"]] += 1
            lineage_counts[rendered["source_lineage"]] += 1
            if rendered["format"]:
                format_counts[rendered["format"]] += 1
                profile_formats[rendered["format"]].add(item["name"])
            rendered_inputs.append(rendered)
        primary_path = resolve_case_path(item, model_root, repository, v5, v6)
        rendered_case = dict(item)
        rendered_case["inputs"] = rendered_inputs
        rendered_case["resolved_path"] = str(primary_path) if primary_path else None
        rendered_case["path"] = display_path(primary_path, model_root, repository)
        rendered_case["status"] = "present" if all(row["status"] == "present" for row in rendered_inputs) else "missing-input"
        rendered_case["lanes"] = [1, 4]
        rendered_case["formats"] = sorted({row["format"] for row in rendered_inputs if row["format"]})
        primary = next(row for row in rendered_inputs if row["relative_path"] == item["relative_path"])
        if primary.get("bytes") is not None:
            rendered_case["format"] = primary["format"]
            rendered_case["bytes"] = primary["bytes"]
            rendered_case["sha256"] = primary.get("sha256")
        rendered_case["catalog_sha256"] = next((
            file["sha256"]
            for catalog_id in primary["source_catalog_ids"]
            for file in by_id[catalog_id]["files"]
            if file.get("sha256") == primary.get("sha256")
        ), None)
        rendered_case["hash_provenance"] = {
            "algorithm": "sha256",
            "computed": bool(primary.get("sha256")),
            "primary_role": primary["role"],
            "primary_lineage": primary["source_lineage"],
            "input_count": len(rendered_inputs),
        }
        for catalog_id in item["catalog_ids"]:
            mapped[catalog_id].append(item["name"])
        rendered_cases.append(rendered_case)

    catalog_rows = []
    for entry in catalog:
        files = catalog_files(entry, model_root)
        weight_files = [row for row in files if Path(row["path"]).suffix.lower() in WEIGHT_SUFFIXES]
        profiles = mapped.get(entry["id"], [])
        coverage = "executed-profile" if profiles else "not-in-current-run"
        row = {
            "id": entry["id"],
            "group": entry["group"],
            "kind": entry["kind"],
            "revision": entry["revision"],
            "entry": entry["entry"],
            "benchmark_profiles": profiles,
            "coverage": coverage,
            "local_weight_status": "present" if any(item["present"] for item in weight_files) else "missing",
            "files": files,
        }
        if coverage == "not-in-current-run":
            row["reason"] = unmapped_reason(entry, files)
        catalog_rows.append(row)

    suite_counts = Counter(item["suite"] for item in rendered_cases)
    status_counts = Counter(item["status"] for item in rendered_cases)
    kind_counts = Counter(entry["kind"] for entry in catalog)
    mapped_counts = Counter(entry["coverage"] for entry in catalog_rows)
    manifest = {
        "schemaVersion": SCHEMA_VERSION,
        "model_root": str(model_root),
        "catalog": display_path(args.catalog.resolve(), model_root, repository),
        "policy": {
            "commercial_ocr_excluded": True,
            "fresh_processes": True,
            "serialized": True,
            "download_weights": False,
        },
        "lane_policy": {
            "lanes": [1, 4],
            "logical_cpu_counts": {"1": 1, "4": 4},
            "windows_affinity_masks": AFFINITY_MASKS,
            "page_cache_policy": "Fresh process; the runner does not evict the OS page cache.",
            "dedicated_ocr_workers_at_four_lanes": True,
        },
        "metrics_contract": metrics_contract(),
        "summary": {
            "catalog_entries": len(catalog),
            "catalog_kinds": dict(sorted(kind_counts.items())),
            "catalog_coverage": dict(sorted(mapped_counts.items())),
            "profiles": len(rendered_cases),
            "profiles_by_suite": dict(sorted(suite_counts.items())),
            "profile_status": dict(sorted(status_counts.items())),
            "input_status": dict(sorted(input_status_counts.items())),
            "input_formats": dict(sorted(format_counts.items())),
            "profiles_by_format": {
                key: {"count": len(value), "profiles": sorted(value)}
                for key, value in sorted(profile_formats.items())
            },
            "source_lineages": dict(sorted(lineage_counts.items())),
        },
        "profiles": rendered_cases,
        "catalog_entries_detail": catalog_rows,
        "not_in_current_run": [
            {
                "id": entry["id"],
                "group": entry["group"],
                "kind": entry["kind"],
                "reason": entry["reason"],
                "local_weight_status": entry["local_weight_status"],
            }
            for entry in catalog_rows if entry["coverage"] == "not-in-current-run"
        ],
    }
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
