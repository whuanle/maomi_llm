"""Independent SentencePiece oracle for every frozen nmt_nfkc rule key."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--research-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    source, rules = a.model_dir / "source.spm", a.research_dir / "source.normalizer.json"
    if hashlib.sha256(source.read_bytes()).hexdigest() != "5775ddc9e3ff2fae91554da56468ad35ff56edaba870fea74447bc7234bfdaa8":
        raise ValueError("Source SentencePiece hash mismatch")
    if hashlib.sha256(rules.read_bytes()).hexdigest() != "f59d0e687729d3c140e406b9a5c58ca8bb9b9df18ebca4692d0faa9eb7b10c39":
        raise ValueError("Frozen normalizer rule-key hash mismatch")
    if a.output.exists():
        raise ValueError("Output exists; choose a new path")
    import sentencepiece as spm
    if spm.__version__ != "0.2.0":
        raise ValueError("Expected SentencePiece 0.2.0")
    entries = json.loads(rules.read_text(encoding="utf-8"))["entries"]
    if len(entries) != 224679:
        raise ValueError("Expected all 224679 rule keys")
    processor = spm.SentencePieceProcessor(model_file=str(source))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", encoding="utf-8", newline="\n") as stream:
        for key, _ in entries:
            stream.write(json.dumps([key, processor.normalize(key)], ensure_ascii=True, separators=(",", ":")) + "\n")
    print(len(entries), hashlib.sha256(a.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
