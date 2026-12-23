"""Locate and verify the offline model collection. No inference is executed."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "artifacts/ocr-cpu/validation"
ORIGINAL = Path(os.environ.get("OCR_ORIGINAL", ROOT.parent / "maomi_llm"))
CATALOG = Path(os.environ.get("OCR_CATALOG", ORIGINAL / "artifacts/ocr-article-463f4eee/OcrDemo/models"))
BENCH = Path(os.environ.get("OCR_BENCH", "G:/models/maomi-bench"))
WORKER = Path(
    os.environ.get("OCR_PYTHON", Path(tempfile.gettempdir()) / "maomi-pleias-bench-venv/Scripts/python.exe")
)
FIX = ROOT / "tests/fixtures/real-models/ocr"
OFFLINE = {
    "v3-en": (
        "PpOcrV3",
        BENCH / "pp-ocrv3-rec-en/model-f32.gguf",
        "a830a844f333e351139942b7670051b258c50acd418e2f06fa7faf26ea8355d1",
    ),
    "v3-zh": (
        "PpOcrV3",
        BENCH / "pp-ocrv3-rec-zh/model-f32.gguf",
        "c27bc823e24d2d265c6e26c99769b207f248c1e124bb208438a83100b1603896",
    ),
    "v4": (
        "PpOcrV4",
        ORIGINAL / "artifacts/models/gguf/rec-f32.gguf",
        "746e754d7e22c53661708a8e620f1c44d6da8d4fc963dd8281271db0b12300e7",
    ),
    "v5": (
        "PpOcrV5",
        BENCH / "pp-ocrv5-mobile-rec-onnx/model-f32.gguf",
        "48d77c63ba70617f9f51aa693de53df5a7067be2fdef712ba7131c6737a09a1c",
    ),
}


def verify(path, expected, size=None):
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Length mismatch: {path}")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA mismatch: {path}")
    return dict(path=str(path), size=path.stat().st_size, sha256=actual)


def prepare():
    from PIL import Image

    ART.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((ROOT / "src/Maomi.LLM.Models/catalog.json").read_bytes())
    collection = {}
    for record in manifest:
        if record["group"] != "OCR" or record["kind"] != "Ready":
            continue
        name = record["id"]
        base = CATALOG / name
        files = [verify(base / f["path"], f["sha256"], f["bytes"]) for f in record["files"]]
        # Legacy ONNX sources use the separate Runtime.Onnx API rather than the GGUF adapters.
        package = None
        if name.startswith("pp-ocrv6-") and name != "pp-ocrv6-tiny-rec":
            package = "PpOcrV6"
        if name == "pp-ocrv5-mobile-rec-safetensors":
            package = "PpOcrV5"
        if name == "indra-ocr":
            package = "Indra"
        if name.startswith("pleias-"):
            package = "Pleias"
        collection[name] = dict(package=package, entry=str(base / record["entry"]), files=files)
    for name, (package, path, digest) in OFFLINE.items():
        collection[name] = dict(package=package, entry=str(path), files=[verify(path, digest)])
    verify(FIX / "manifest.json", "790c1d345f788b1fe964c48f41db0781af95bbb6711581450e7e788411174b15")
    for item in json.loads((FIX / "manifest.json").read_bytes())["raw_assets"]:
        verify(FIX / item["path"], item["sha256"], item["bytes"])
    page = ROOT / "tests/Maomi.LLM.Indra.Tests/page.png"
    verify(page, "9c30d585f214f0ac645f5b122620d3c9ec2fec05880bcb553a9ed2d2d40c3c4d")
    image = Image.open(page).convert("RGB")
    if image.size != (820, 520):
        raise ValueError(image.size)
    (ART / "page.rgb").write_bytes(image.tobytes())
    if (ROOT / "src/Maomi.LLM.Runtime.Ocr.Pleias").exists() and not WORKER.is_file():
        raise FileNotFoundError(WORKER)
    data = dict(
        models=collection,
        worker=str(WORKER),
        fixtures=str(FIX),
        catalog=str(CATALOG),
        research=str(ORIGINAL / "artifacts/model-research"),
        modelsRoot=str(ORIGINAL / "artifacts/models"),
    )
    (ART / "models.json").write_text(json.dumps(data, indent=2), encoding="utf8")
    print(
        f"Verified {len(collection)} model entries, {sum(len(row['files']) for row in collection.values())} files"
    )
    return data


if __name__ == "__main__":
    prepare()
