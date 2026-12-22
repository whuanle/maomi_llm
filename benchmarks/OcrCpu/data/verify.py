"""Validate immutable manifests, image hashes, dimensions, and split isolation."""

from collections import Counter
from hashlib import sha256
import csv
import json

from score import ROOT, load

DIGESTS = {
    "pages": "5b5c260639185102a3b7b5612e204d32090a7bdf637a6e89625e71265ea105ef",
    "lines": "57bf303fd2a331852c771e418083358b7a5da87af762e34babaa79e16a0737a2",
    "detection": "07dae69390c052134c813339d1f9b9ef269c4c6556787099d6459b44bb48ebee",
    "mobile": "05d899437bdab7bf94e43fa8e52e6a8c335b3ec0ca852d4b364fec5018b5ee6a",
    "edges": "ffb7bbc7f1a9af37708d0fee70bbb77dfc7f0f99fea990f8c6cb2628d378b2b9",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inventory():
    # The public inventory contains no transcription or receipt entities.
    columns = [
        "dataset",
        "split",
        "id",
        "source",
        "group",
        "page",
        "width",
        "height",
        "format",
        "sha256",
        "source_width",
        "source_height",
        "source_sha256",
        "nboxes",
        "width48",
        "width320",
        "expected",
    ]
    with (ROOT / "inventory.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for name in DIGESTS:
            for row in load(ROOT / f"{name}.jsonl").values():
                writer.writerow(dict(dataset=name, **row))


def check():
    assets, originals, summary = {}, {}, {}
    pages = load(ROOT / "pages.jsonl")
    for name, digest in DIGESTS.items():
        path = ROOT / f"{name}.jsonl"
        require(sha256(path.read_bytes()).hexdigest() == digest, f"Manifest mismatch: {name}")
        items = list(load(path).values())
        for row in items:
            file = ROOT / row["path"]
            require(file.resolve().is_relative_to(ROOT), f"Invalid fixture path {file}")
            require(sha256(file.read_bytes()).hexdigest() == row["sha256"], f"Invalid image: {file}")
            require(row["sha256"] not in assets, f"Duplicate asset: {row['id']}")
            assets[row["sha256"]] = row["id"]
            if "source_sha256" in row:
                source_hash = row["source_sha256"]
                require(source_hash not in originals, f"Duplicate source: {row['id']}")
                originals[source_hash] = row["id"]
            if name == "lines":
                source = pages[row["page"]]
                require(source["split"] == row["split"], f"Crop leakage: {row['id']}")
                box = next(b for b in source["boxes"] if b["id"] == row["id"])
                require(all(row[k] == box[k] for k in box), f"Label mismatch: {row['id']}")
                x1, y1, x2, y2 = box["box"]
                require((x2 - x1, y2 - y1) == (row["width"], row["height"]), f"Crop dimension: {row['id']}")
        test = [row for row in items if row["split"] == "test"]
        summary[name] = dict(
            sha256=digest,
            splits=Counter(row["split"] for row in items),
            groups=Counter(row["group"] for row in test),
            formats=Counter(row.get("format", "invalid") for row in test),
            resized=sum(row.get("source_sha256", row["sha256"]) != row["sha256"] for row in test),
            pixels=sum(row["width"] * row["height"] for row in test),
            labels=sum(len(row["boxes"]) for row in test) if "boxes" in test[0] else None,
        )
    return summary


if __name__ == "__main__":
    data = json.dumps(check(), indent=2)
    inventory()
    print(data)
    (ROOT / "verified.json").write_text(data + "\n", encoding="utf8")
