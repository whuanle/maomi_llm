"""Verify the checkpoint and input inventories and record the binaries used in the comparison."""
import hashlib
import json
import sys
from pathlib import Path

from matrix import ASSETS, BENCH, HERE, LAB, OCR, VISION
from translation import REF, WEIGHTS

sys.path.insert(0, str(BENCH / "Embedding.Cpu"))
from run import lab, mini, models, root

files = {}


def record(path, expected=None):
    with path.open("rb") as stream:
        value = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected and value != expected.lower():
        raise ValueError(f"Hash mismatch for {path}")
    files[path.as_posix()] = value


def verify():
    results = BENCH / "Embedding.Cpu/results"
    assets = {a["id"]: a for a in json.loads((results / "assets.json").read_bytes())}
    for index, model in enumerate(models):
        for item in assets[model]["files"]:
            record(root / model / item["path"], item["sha256"])
        if index < 6:
            onnx = mini / "onnx/model.onnx" if index == 1 else lab / (model + ".onnx")
            record(onnx, (results / (model + ".onnx.sha256")).read_text().strip())
    for name, meta in json.loads((results / "corpus.json").read_bytes()).items():
        if name.startswith(("warm-", "doc-", "query-")):
            record(lab / name, meta["sha256"])
    hashes = json.loads((BENCH / "Translation.Cpu/encoder/weights.json").read_bytes())
    for family, path in WEIGHTS.items():
        if family == "qingyi":
            record(path, "27684505978dfa1aa7f2a2dd391e7183111c5a65fb328b561b47b9c966291025")
        else:
            tail = "/".join(path.parts[-3:])
            expected, = [r["Hash"] for r in hashes if r["Path"].replace("\\", "/").endswith(tail)]
            record(path, expected)
            receipt = REF / f"conversion/{family}-float32.json"
            record(receipt)
            for name, digest in json.loads(receipt.read_bytes())["converted"].items():
                record(Path("G:/mt-lab/ref/converted") / f"{family}-float32" / name, digest)
    for pair in ("en-zh", "zh-en"):
        for split in ("dev", "warmup"):
            record(REF / f"data/{split}.{pair}.jsonl")
    for mode in ("det", "rec"):
        record(OCR / mode / "manifest.jsonl")
        for file in sorted((OCR / "reference" / ("v6det" if mode == "det" else "ch_PP-OCRv4_rec_infer")).glob("inference.*")):
            record(file)
    for path in [OCR / "models/det.onnx", OCR / "models/v4.gguf", ASSETS / "model-research/ocr/rec-static.onnx",
                 ASSETS / "model-research/ocr/ctc-characters.json"]:
        record(path)
    for name in ("warm0", "test0", "test1", "test2"):
        record(VISION / f"coco/{name}.txt")
    record(VISION / "yolov8n/yolov8n.onnx", "a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d")
    for folder in [LAB / name for name in ("mt", "batch", "embed", "vision")] + [
            BENCH.parent / "artifacts/ocr-cpu/community-1227"]:
        for binary in sorted(folder.glob("*.dll")):
            record(binary)
    (HERE / "sha256.json").write_text(json.dumps(files, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    verify()
