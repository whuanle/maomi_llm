"""Prepare verified local Marian exports, run ben sweeps, score native predictions.

No Runtime code invokes Python. All inference measurements call the C# ben executable.
Use the existing translation research venv for the score stage (SacreBLEU 2.5.1).
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

EXPORTS = {
    "f16": (159865952, "a341c486ce21b26f81f62b5ec3223d00132ad08342e3119c6e6befb8ad335fbd"),
    "q8_0": (87377792, "5abeccb151d6778d8cb632367d038fc7b8d345af469a573833185afaf637a2b2"),
}
MODELS = {"f32": (314507360, "a699f3469067079dc1fe20f6431bd7853ef3a2feb9ecf9bcab5179f8a1be5e63"), **EXPORTS}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(root, exports):
    rows = []
    for precision, (size, sha) in MODELS.items():
        name = f"maomi-marian-en-zh-{precision}.gguf"
        destination = root / "opus-mt-en-zh/gguf" / name
        source = destination if precision == "f32" else exports / name
        if source.stat().st_size != size or digest(source) != sha:
            raise ValueError(f"Unverified export: {source}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists() or destination.stat().st_size != size or digest(destination) != sha:
            shutil.copyfile(source, destination)
        if digest(destination) != sha:
            raise ValueError(f"Copy hash mismatch: {destination}")
        rows.append({"precision": precision, "path": destination.relative_to(root).as_posix(), "bytes": size, "sha256": sha,
                     "architecture": "maomimarian", "parameters": 77943296, "sourceRevision": "408d9bc410a388e1d9aef112a2daba955b945255"})
    (root / "translation-matrix.json").write_text(json.dumps({"models": rows, "scope": "Existing frozen offline exports; no new checkpoint conversion or download."}, indent=2), encoding="utf-8")


def invoke(ben, output, model, *options):
    executable = [str(ben.resolve())] if ben.suffix.lower() == ".exe" else ["dotnet", str(ben)]
    command = [*executable, "--translation", str(model), "--json", str(output), *options]
    log = output.with_suffix(".log")
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=3900)
    if process.returncode:
        raise RuntimeError(f"ben exited {process.returncode}; see {log}")
    files = [ben]
    for name in ["Maomi.LLM.Runtime.dll", "Maomi.LLM.Runtime.Translation.Marian.dll", "Maomi.LLM.Runtime.Translation.dll"]:
        sibling = ben.parent / name
        if sibling.exists():
            files.append(sibling)
    output.with_suffix(".build.json").write_text(json.dumps({"binaries": [{"path": str(path.resolve()), "sha256": digest(path)} for path in files],
                                                            "timingEnvironment": "Shared Windows host with concurrent model chats, builds and inference; exploratory timings, no isolation or SLO claim."}, indent=2), encoding="utf-8")
    print(output.name, "complete", flush=True)


def compatibility(args):
    catalog = json.loads((args.root / "catalog.lock.json").read_text(encoding="utf-8"))
    results = []
    for entry in catalog["models"]:
        if entry["task"] != "translation":
            continue
        weight = next(f for f in entry["files"] if f["file"].endswith((".safetensors", ".bin")))
        path = args.root / entry["id"] / weight["file"]
        if path.stat().st_size != weight["bytes"] or digest(path) != weight["sha256"]:
            raise ValueError(f"Source weight integrity failed: {path}")
        output = args.output / f"unsupported-{entry['id']}.json"
        # Never let a stale successful report disguise an unsuccessful invocation.
        if output.exists():
            output.unlink()
        invoke(args.ben, output, path, "--compatibility-probe", "true")
        probe = json.loads(output.read_text(encoding="utf-8"))
        validate_source_probe(path, weight["sha256"], probe)
        results.append({"id": entry["id"], "repo": entry["repo"], "revision": entry["revision"], "sourceFormat": entry["format"],
                        "sha256": weight["sha256"], "assetsVerified": True, "loadSupported": False, "probeExitCode": 0,
                        "containerStatus": probe["containerStatus"], "fileFormat": probe["fileFormat"], "architecture": probe["architecture"], "compute": probe["compute"], "loadError": probe["loadError"],
                        "reason": "Container is valid; the model architecture has no native adapter." if probe["loadError"] == "UnsupportedArchitecture" else "PyTorch source container is unsupported; Marian needs offline export and NLLB also needs a native adapter.", "inferenceMs": None})
    for precision, (size, sha) in ([] if args.source_only else MODELS.items()):
        output = args.output / f"compatibility-{precision}.json"
        invoke(args.ben, output, args.root / f"opus-mt-en-zh/gguf/maomi-marian-en-zh-{precision}.gguf", "--iterations", "1", "--warmup", "0")
        report = json.loads(output.read_text(encoding="utf-8"))
        if report["modelSha256"] != sha or report["controlledAfterUnloadBytes"] != 0:
            raise ValueError("Derived model report integrity/lifetime failure")
        results.append({"id": f"opus-mt-en-zh-{precision}", "sourceFormat": "gguf", "sha256": sha, "assetsVerified": True,
                        "loadSupported": True, "loadMs": report["loadMs"], "inferenceMs": report["first"][0]["milliseconds"], "text": report["first"][0]["text"]})
    (args.output / "compatibility.json").write_text(json.dumps({"schemaVersion": 2, "sourceOnly": args.source_only,
        "measurementScope": "Structured Inspect and actual Load. Probe exit 0 means the compatibility report completed, not executable model support. Source inference metrics stay null.", "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")


def validate_source_probe(path, expected_sha, probe):
    if probe.get("modelSha256") != expected_sha or probe.get("loadAttempted") is not True or probe.get("loadSupported") is not False or probe.get("controlledAfterUnloadBytes") != 0 or probe.get("inferenceMs") is not None:
        raise ValueError("Invalid compatibility identity/load/lifetime/inference report")
    if path.suffix == ".safetensors":
        if probe.get("fileFormat") != "Safetensors" or probe.get("containerStatus") != "Valid" or probe.get("architecture") != "hunyuan_v1_dense" or probe.get("loadError") != "UnsupportedArchitecture" or probe.get("compute") == "Supported":
            raise ValueError("Expected valid Hunyuan safetensors with unsupported architecture")
    elif probe.get("containerStatus") != "Invalid" or probe.get("loadError") != "InvalidFormat":
        raise ValueError("Expected unsupported PyTorch source container")


def sweep(args):
    long = "The translation model runs locally on the CPU. Each request owns its cache, and different requests share the same model weights. Please preserve the order number 1234567890 and the version number 2.0."
    for precision in MODELS:
        model = args.root / f"opus-mt-en-zh/gguf/maomi-marian-en-zh-{precision}.gguf"
        for mode in ["scalar", "auto"]:
            for name, text in [("short", "Hello, world!"), ("long", long)]:
                invoke(args.ben, args.output / f"sweep-{precision}-{mode}-{name}.json", model, "--mode", mode, "--text", text, "--iterations", "5", "--warmup", "1")
        for permits in [1, 2]:
            invoke(args.ben, args.output / f"sweep-{precision}-auto-sessions2-permits{permits}.json", model, "--sessions", "2", "--threads", str(permits), "--iterations", "5", "--warmup", "1")


def corpus(args):
    for precision in MODELS:
        invoke(args.ben, args.output / f"corpus-{precision}.json", args.root / f"opus-mt-en-zh/gguf/maomi-marian-en-zh-{precision}.gguf",
               "--corpus", str(args.assets / "translation/evaluation-corpus.jsonl"), "--iterations", "5", "--warmup", "1", "--timeout-seconds", "3600", "--mode", args.run_mode)


def score(args):
    import sacrebleu
    rows = [json.loads(line) for line in (args.assets / "translation/evaluation-corpus.jsonl").read_text(encoding="utf-8").splitlines()]
    f32 = json.loads((args.assets / "translation/reference-F32.json").read_text(encoding="utf-8"))
    results = []
    for precision in MODELS:
        report = json.loads((args.output / f"corpus-{precision}.json").read_text(encoding="utf-8"))
        if report["modelSha256"] != MODELS[precision][1] or report["corpusSha256"] != digest(args.assets / "translation/evaluation-corpus.jsonl"):
            raise ValueError("Corpus/model hash mismatch")
        predictions = report["corpus"]
        if len(rows) != 56 or len(predictions) != len(rows) or [r["id"] for r in rows] != [p["id"] for p in predictions] or any(p["reachedTokenLimit"] for p in predictions):
            raise ValueError("Incomplete or truncated corpus")
        baseline = json.loads((args.assets / f"translation/reference-{precision.upper()}.json").read_text(encoding="utf-8"))
        bleu, chrf = sacrebleu.metrics.BLEU(tokenize="zh"), sacrebleu.metrics.CHRF(word_order=0)
        hypotheses, references = [p["text"] for p in predictions[:48]], [r["reference"] for r in rows[:48]]
        b, c = bleu.corpus_score(hypotheses, [references]).score, chrf.corpus_score(hypotheses, [references]).score
        agreement = sum(p["tokenIds"] == r["output_ids"] for p, r in zip(predictions, baseline["translations"]))
        f32_agreement = sum(p["tokenIds"] == r["output_ids"] for p, r in zip(predictions, f32["translations"]))
        boundaries = [{"id": r["id"], "passed": all(term in p["text"] for term in r["checks"]), "text": p["text"]} for r, p in zip(rows, predictions) if r["checks"]]
        result = {"precision": precision, "samples": 56, "bleu48": b, "chrF48": c, "bleuSignature": str(bleu.get_signature()), "chrFSignature": str(chrf.get_signature()),
                  "samePrecisionExactSequences": agreement, "f32ExactSequences": f32_agreement, "boundaryPasses": sum(row["passed"] for row in boundaries), "boundaries": boundaries,
                  "corpusInferenceSeconds": sum(p["milliseconds"] for p in predictions) / 1000}
        original_boundaries = {row["id"]: all(row["checks"].values()) for row in f32["boundaries"]}
        no_new_boundary_failure = all(row["passed"] or not original_boundaries[row["id"]] for row in boundaries)
        result["passed"] = agreement == 56 and f32["bleu"] - b <= (0 if precision == "f32" else 1 if precision == "f16" else 2) and f32["chrF"] - c <= (0 if precision == "f32" else 1 if precision == "f16" else 2) and f32_agreement / 56 >= (1 if precision == "f32" else .9 if precision == "f16" else .7) and no_new_boundary_failure
        results.append(result)
    (args.output / "quality.json").write_text(json.dumps({"results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    if not all(r["passed"] for r in results):
        raise ValueError("Native quality gate failed; see quality.json")
    print(json.dumps(results, ensure_ascii=True, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["prepare", "compatibility", "sweep", "corpus", "score"], required=True)
    parser.add_argument("--root", type=Path, default=Path("G:/models/maomi-bench"))
    parser.add_argument("--exports", type=Path, default=Path("artifacts/models/opus-mt-en-zh"))
    parser.add_argument("--assets", type=Path, default=Path("artifacts/model-research"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/translation"))
    parser.add_argument("--run-mode", choices=["auto", "scalar"], default="auto")
    parser.add_argument("--source-only", action="store_true", help="Probe original source containers without inference or timing reruns")
    parser.add_argument("--ben", type=Path, default=Path("artifacts/translation-marian/build/bin/Maomi.LLM.Translation.Benchmarks/release/Maomi.LLM.Translation.Benchmarks.dll"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        prepare(args.root, args.exports)
    else:
        globals()[args.stage](args)


if __name__ == "__main__":
    main()
