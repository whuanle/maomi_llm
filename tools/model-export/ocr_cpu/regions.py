"""Prepare a small text-region smoke test from a pinned OmniDocBench snapshot."""

import argparse
from hashlib import sha256
from pathlib import Path
import json

from PIL import Image

REVISION = "aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec"
LABELS_SHA256 = "a45cd84b04ad8b793e775089640e6b681209abea33ead54c1828ddca35fae496"


def prepare(root, output, download=False):
    def source(name, expected):
        path = root / name
        if download and not path.is_file():
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                "opendatalab/OmniDocBench",
                name,
                revision=REVISION,
                repo_type="dataset",
                local_dir=root,
            )
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Wrong dataset file: {path}")
        return path

    annotations = json.loads(
        source("OmniDocBench.json", LABELS_SHA256).read_text(encoding="utf8")
    )
    pages = {f"images/{p['page_info']['image_path']}": p for p in annotations}
    indices = json.loads(
        Path(__file__).with_name("regions.json").read_text(encoding="utf8")
    )
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for n, spec in enumerate(indices):
        page = pages[spec["page"]]
        block = next(b for b in page["layout_dets"] if b["anno_id"] == spec["block"])
        x, y = block["poly"][::2], block["poly"][1::2]
        with Image.open(source(spec["page"], spec["sha256"])) as img:
            box = (
                max(0, int(min(x)) - 2),
                max(0, int(min(y)) - 2),
                min(img.width, int(max(x)) + 3),
                min(img.height, int(max(y)) + 3),
            )
            dest = output / f"{n}.png"
            img.convert("RGB").crop(box).save(dest)
        records.append(
            dict(
                image=dest.name,
                text=block["text"].strip(),
                page=spec["page"],
                block=spec["block"],
                sha256=sha256(dest.read_bytes()).hexdigest(),
            )
        )
    (output / "cases.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    prepare(args.dataset, args.output, args.download)
