"""Fetch the two pinned Paddle CPU inference models, checking every imported byte."""
from pathlib import Path
import hashlib
import json
import tarfile
import urllib.request


root = Path(__file__).resolve().parents[3]
dest = root / "artifacts/ocr-cpu/reference"
dest.mkdir(parents=True, exist_ok=True)


def fetch(url, name, expected):
    path = dest / name
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        with urllib.request.urlopen(url, timeout=90) as stream:
            content = stream.read()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Unexpected download for {name}")
        path.write_bytes(content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Changed asset {name}")
    return path


tar = fetch("https://paddleocr.bj.bcebos.com/PP-OCRv4/chinese/ch_PP-OCRv4_rec_infer.tar",
            "ch_PP-OCRv4_rec_infer.tar", "830ea228e20c2b30c4db9666066c48512f67a63f5b1a32d0d33dc9170040ce7d")
with tarfile.open(tar) as archive:
    for ext in ("pdmodel", "pdiparams"):
        rel = f"ch_PP-OCRv4_rec_infer/inference.{ext}"
        path = dest / rel
        path.parent.mkdir(exist_ok=True)
        data = archive.extractfile(rel).read()
        if not path.exists():
            path.write_bytes(data)
        if data != path.read_bytes():
            raise ValueError(f"Changed asset {rel}")

models = json.loads((root / "src/Maomi.LLM.Models/catalog.json").read_text(encoding="utf-8-sig"))
repo = next(x["repository"] for x in models if x["id"] == "pp-ocrv6-tiny-det-onnx")
name = repo.split("/tree/")[0].removesuffix("_onnx").removesuffix("-onnx")
revision = "d3177d4e5551463292a61e27cfca2b53e7c3fe9d"
for ext, sha in (("json", "935c18972799dd8f2a2ff424b9f8b2c6adee4b89f3a76f0746210ec33ba9b3d8"),
                 ("pdiparams", "853f7ed317d4f2f80de646842e5bbc32f9d39c601562cbe466cda42e4bafb1b1")):
    fetch(f"{name}/resolve/{revision}/inference.{ext}", f"v6det/inference.{ext}", sha)
