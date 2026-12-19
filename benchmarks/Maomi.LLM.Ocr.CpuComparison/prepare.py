from pathlib import Path
import hashlib
import json
import shutil
import struct
import sys

import yaml


ROWS_SHA256 = "99cf28b03f8a98e28ee60325bc18201d926da18e04c5b4032ba10eeb5a96fe1b"
V5_DICTIONARY_SHA256 = "d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b"
V6_DICTIONARY_SHA256 = "2af150bab777d86fa1ce821f6a37eabea90f1bb99ab9c41f031262e892a747bc"
CORPUS_ROWS = 176


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def file_sha256(path):
    return sha256(path.read_bytes())


def resolve_corpus(corpus):
    corpus = corpus.resolve()
    for candidate in (corpus, corpus / "data"):
        if (candidate / "rows.tsv").is_file():
            return candidate
    raise FileNotFoundError(f"No pinned rows.tsv found under {corpus}")


def copy_corpus(source, destination):
    rows_path = source / "rows.tsv"
    rows_hash = file_sha256(rows_path)
    if rows_hash != ROWS_SHA256:
        raise ValueError(f"Unexpected corpus hash: {rows_hash}")
    rows = rows_path.read_text(encoding="utf8").splitlines()
    if len(rows) != CORPUS_ROWS:
        raise ValueError(f"Expected {CORPUS_ROWS} corpus rows, found {len(rows)}")

    destination.mkdir()
    keys = set()
    copied_bytes = 0
    for index, row in enumerate(rows, start=1):
        parts = row.split("\t")
        if len(parts) != 5:
            raise ValueError(f"Corpus row {index} does not have five fields")
        key, width_text, height_text, truth, expected = parts
        if not key or Path(key).name != key or key in keys or not truth:
            raise ValueError(f"Invalid corpus row {index}: {key}")
        keys.add(key)
        width, height = int(width_text), int(height_text)
        if width <= 0 or height <= 0 or width * 48 > 320 * height:
            raise ValueError(f"Invalid corpus dimensions for {key}")
        pixel_path = source / f"{key}.rgb"
        pixels = pixel_path.read_bytes()
        if len(pixels) != width * height * 3:
            raise ValueError(f"Pixel length mismatch for {key}")
        actual = sha256(pixels)
        if actual != expected:
            raise ValueError(f"Pixel hash mismatch for {key}: {actual}")
        shutil.copyfile(pixel_path, destination / pixel_path.name)
        copied_bytes += len(pixels)

    shutil.copyfile(rows_path, destination / rows_path.name)
    if file_sha256(destination / rows_path.name) != ROWS_SHA256:
        raise ValueError("Copied corpus hash changed")
    return {
        "source": str(source),
        "rows": len(rows),
        "rows_sha256": ROWS_SHA256,
        "pixel_files": len(keys),
        "pixel_bytes": copied_bytes,
    }


def prepare_v5_dictionary(model_dir):
    manifest = json.loads((model_dir / "export-manifest.json").read_text())
    for file_name, hash_key in (
        ("static-48x320.onnx", "static_sha256"),
        ("model-f32.gguf", "sha256"),
        ("original.onnx", "original_sha256"),
    ):
        digest = file_sha256(model_dir / file_name)
        if digest != manifest[hash_key]:
            raise ValueError(f"V5 model input differs for {file_name}: {digest}")
        print(file_name, digest)

    labels = yaml.safe_load(
        (model_dir / "upstream-inference.yml").read_text(encoding="utf8")
    )["PostProcess"]["character_dict"]
    canonical = b"".join(
        struct.pack("<I", len(character.encode())) + character.encode()
        for character in ["blank", *labels, " "]
    )
    if sha256(canonical) != manifest["dictionary_sha256"] or len(labels) != 18383:
        raise ValueError("Unexpected V5 dictionary metadata")
    dictionary = ("\n".join(labels) + "\n").encode()
    if sha256(dictionary) != V5_DICTIONARY_SHA256:
        raise ValueError("Unexpected V5 dictionary bytes")
    return dictionary


def prepare_v6_dictionary(corpus):
    candidates = (corpus / "dict-v6.txt", corpus.parent / "dict-v6.txt")
    for source in candidates:
        if source.is_file():
            dictionary = source.read_bytes()
            if sha256(dictionary) != V6_DICTIONARY_SHA256:
                raise ValueError(f"Unexpected V6 dictionary hash at {source}")
            return dictionary, str(source), "copied"

    characters_path = (
        Path(__file__).resolve().parents[2]
        / "src/Maomi.LLM.Runtime.Ocr.PpOcrV6/characters.json"
    )
    characters = json.loads(characters_path.read_text(encoding="utf8"))
    if (
        len(characters) != 6906
        or characters[0] != "blank"
        or characters[-1] != " "
    ):
        raise ValueError("Unexpected V6 runtime character metadata")
    dictionary = ("\r\n".join(characters[1:-1]) + "\r\n").encode()
    if sha256(dictionary) != V6_DICTIONARY_SHA256:
        raise ValueError("Unexpected V6 runtime dictionary bytes")
    return dictionary, str(characters_path), "materialized"


if len(sys.argv) != 4:
    raise SystemExit("usage: prepare.py CORPUS_DIR V5_DIR OUTPUT_DIR")

corpus_dir = resolve_corpus(Path(sys.argv[1]))
v5_dir = Path(sys.argv[2]).resolve()
output_dir = Path(sys.argv[3]).resolve()
if output_dir.exists():
    raise FileExistsError(f"Output directory already exists: {output_dir}")

v5_dictionary = prepare_v5_dictionary(v5_dir)
v6_dictionary, v6_source, v6_mode = prepare_v6_dictionary(corpus_dir)
output_dir.mkdir(parents=True)
(output_dir / "dict.txt").write_bytes(v5_dictionary)
(output_dir / "dict-v6.txt").write_bytes(v6_dictionary)
corpus_provenance = copy_corpus(corpus_dir, output_dir / "data")
corpus_provenance.update(
    {
        "schemaVersion": 1,
        "mode": "fixed-corpus",
        "v5_dictionary_sha256": V5_DICTIONARY_SHA256,
        "v6_dictionary_sha256": V6_DICTIONARY_SHA256,
        "v6_dictionary_source": v6_source,
        "v6_dictionary_mode": v6_mode,
    }
)
(output_dir / "corpus-provenance.json").write_text(
    json.dumps(corpus_provenance, ensure_ascii=False, indent=2) + "\n",
    encoding="utf8",
)
print("rows", CORPUS_ROWS, ROWS_SHA256)
print("dict-v6.txt", V6_DICTIONARY_SHA256, v6_mode, v6_source)
