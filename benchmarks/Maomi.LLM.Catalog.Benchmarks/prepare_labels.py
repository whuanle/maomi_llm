"""Prepare class-indexed character lists for the catalog ONNX recognition models."""
from pathlib import Path
import json

import onnx
import yaml


def characters(folder):
    name = folder.name
    if name == "pp-ocrv6-tiny-rec":
        keys = (folder / "ppocr_keys.txt").read_text(encoding="utf-8-sig").rstrip("\n").split("\n")
    elif name == "pp-ocrv5-mobile-rec-onnx":
        config = yaml.safe_load((folder / "upstream-inference.yml").read_text(encoding="utf-8"))
        keys = config["PostProcess"]["character_dict"]
    else:
        path = folder / ("PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx" if name == "pp-ocrv4-rec" else "original.onnx")
        metadata = onnx.load(path).metadata_props
        keys = next(x.value for x in metadata if x.key == "character").rstrip("\n").split("\n")
        # v3 English already has a space. Its final CTC space is a separate class.
    return ["", *keys, " "]


if __name__ == "__main__":
    for model_id, count in [
        ("pp-ocrv3-rec-en", 97), ("pp-ocrv3-rec-zh", 6625), ("pp-ocrv4-rec", 6625),
        ("pp-ocrv5-mobile-rec-onnx", 18385), ("pp-ocrv6-tiny-rec", 6906),
    ]:
        labels = characters(Path("models") / model_id)
        if len(labels) != count:
            raise ValueError(f"{model_id} has {len(labels)} labels, expected {count}")
        Path(model_id + ".json").write_text(json.dumps(labels), encoding="utf-8")
