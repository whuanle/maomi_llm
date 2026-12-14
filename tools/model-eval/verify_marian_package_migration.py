"""Prove the family-package move preserved every native inference source body."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--baseline-evidence", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    root = a.workspace.resolve()
    frozen = json.loads((a.baseline_evidence / "source-binary-evidence.json").read_text(encoding="utf-8"))
    hashes = {row["path"]: row["sha256"] for row in frozen["sources"]}
    names = {"TranslationRuntime.cs": "MarianTranslationRuntime.cs", "TranslationSession.cs": "MarianTranslationSession.cs", "MarianModel.cs": "MarianModel.cs", "MarianProfile.cs": "MarianProfile.cs", "MarianTokenizer.cs": "MarianTokenizer.cs"}
    replacements = [("Maomi.LLM.Runtime.Models.Translation.Marian", "Maomi.LLM.Runtime.Models.Translation"),
                    ("MarianTranslationRuntime", "TranslationRuntime"), ("CreateMarianTranslationSession", "CreateTranslationSession"),
                    ("MarianTranslationSessionOptions", "TranslationSessionOptions"), ("MarianTranslationSession", "TranslationSession"), ("MarianTranslationResult", "TranslationResult")]
    records = []
    for old, new in names.items():
        old_path = "src/Maomi.LLM.Runtime.Translation/" + old
        source = a.baseline_evidence / "source-snapshot" / old_path
        destination = root / "src/Maomi.LLM.Runtime.Translation.Marian" / new
        if hashlib.sha256(source.read_bytes()).hexdigest() != hashes[old_path]:
            raise ValueError(f"Frozen baseline hash mismatch: {source}")
        actual = destination.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
        for before, after in replacements:
            actual = actual.replace(before, after)
        if actual != source.read_text(encoding="utf-8-sig").replace("\r\n", "\n"):
            raise ValueError(f"Non-identity change beyond declared family names: {destination}")
        records.append({"before": old_path, "after": destination.relative_to(root).as_posix(), "beforeSha256": hashes[old_path], "afterSha256": hashlib.sha256(destination.read_bytes()).hexdigest()})
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"passed": True, "allowedChanges": "namespace and public family-specific type/factory names only; normalized line endings/BOM", "sources": records}, indent=2), encoding="utf-8")
    print("PASS all five native source files: arithmetic, schema, tokenizer, cache and limits unchanged")


if __name__ == "__main__":
    main()
