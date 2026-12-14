"""Bind final translation sources, exact measurement binaries and raw reports."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    root, output = a.workspace.resolve(), a.output.resolve()
    if not output.is_relative_to(root / "artifacts/translation"):
        raise ValueError("Evidence output must be under this workspace's artifacts/translation")
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for folder in ["src/Maomi.LLM.Runtime.Translation.Marian", "benchmarks/Maomi.LLM.Translation.Benchmarks"]:
        paths.extend(f for f in (root / folder).rglob("*") if f.is_file() and not {"bin", "obj"} & set(f.parts))
    paths.extend(root / name for name in ["global.json", "Directory.Build.props", "benchmarks/Maomi.LLM.Benchmarks/TranslationBenchmark.cs", "benchmarks/Maomi.LLM.Benchmarks/CatalogBenchmark.cs", "benchmarks/Maomi.LLM.Benchmarks/Program.cs",
                 "tests/Maomi.LLM.RealModel.Tests/TranslationTests.cs", "tests/Maomi.LLM.RealModel.Tests/SuiteRegistry.cs", "tests/Maomi.LLM.Runtime.Tests/Models/TranslationTests.cs", "tests/Maomi.LLM.Runtime.Tests/SuiteRegistry.cs",
                 "tools/model-export/export_marian_f32.py", "tools/model-export/verify_marian_gguf.py", "tools/model-export/test_marian_tools.py", "tools/model-eval/generate_marian_tokenizer_goldens.py",
                 "tools/model-eval/translation_numeric_reference.py", "tools/model-eval/score_translation.py", "tools/model-bench/translation.py", "tools/model-bench/freeze_translation_evidence.py",
                 "docs/models/translation-reference.md"])
    sources = []
    for path in sorted(set(paths)):
        relative = path.relative_to(root)
        destination = output / "source-snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        sources.append({"path": relative.as_posix(), "bytes": path.stat().st_size, "sha256": digest(path)})
    bindings = []
    # Each report directory records the binary it actually executed. Earlier
    # measured builds remain distinct from accepted-source validation binaries.
    for folder, binary in [("final", "final-build/bin/Maomi.LLM.Translation.Benchmarks/release/Maomi.LLM.Translation.Benchmarks.dll"),
                           ("scalar-jit", "final-build/bin/Maomi.LLM.Translation.Benchmarks/release/Maomi.LLM.Translation.Benchmarks.dll"),
                           ("portable-aot", "ben-aot-final/Maomi.LLM.Translation.Benchmarks.exe")]:
        binary = root / "artifacts/translation" / binary
        artifacts = []
        for path in sorted((root / "artifacts/translation" / folder).glob("*.json")):
            artifacts.append({"path": path.relative_to(root).as_posix(), "sha256": digest(path)})
        files = [binary]
        if binary.suffix == ".dll":
            files.extend(binary.parent / name for name in ["Maomi.LLM.Runtime.dll", "Maomi.LLM.Runtime.Translation.dll"])
        bindings.append({"reportFolder": folder, "defaultBinaries": [{"path": f.relative_to(root).as_posix(), "sha256": digest(f)} for f in files], "reports": artifacts,
                         "exceptions": "current-* use accepted-build; qualified-core-* use qualified-core-smoke; aot-* use ben-aot-final; their exact binaries are separately listed below."})
    accepted = []
    for folder in ["accepted-build/bin/Maomi.LLM.Translation.Benchmarks/release", "accepted-build/bin/Maomi.LLM.RealModel.Tests/release", "accepted-aot", "qualified-core-smoke"]:
        for path in sorted((root / "artifacts/translation" / folder).glob("*")):
            if path.is_file() and path.name in {"Maomi.LLM.Runtime.dll", "Maomi.LLM.Runtime.Translation.dll", "Maomi.LLM.Translation.Benchmarks.dll", "Maomi.LLM.RealModel.Tests.dll", "Maomi.LLM.RealModel.Tests.exe"}:
                accepted.append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": digest(path)})
    record = {"timestampUtc": datetime.now(timezone.utc).isoformat(), "sourceScope": "Translation-owned sources and shared files captured read-only; this does not certify unrelated model code or assert old measurement builds equal the final source snapshot.",
              "hardware": {"cpu": "13th Gen Intel(R) Core(TM) i5-13600KF", "cores": 14, "logicalProcessors": 20, "evidence": "Win32_Processor CIM and accepted ben CPUID brand leaves"},
              "timingScope": "Shared host with concurrent builds/inference; exploratory only. No isolated latency/capacity/SLO claim.", "sources": sources, "measurementBindings": bindings, "acceptedAndQualifiedCoreBinaries": accepted}
    (output / "source-binary-evidence.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(len(sources), "source files bound;", len(accepted), "accepted binary records")


if __name__ == "__main__":
    main()
