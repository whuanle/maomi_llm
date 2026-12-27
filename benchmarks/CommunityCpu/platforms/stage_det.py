"""Package the Tiny detection network and all four tensor permutations."""
import hashlib
import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matrix import LAB, BENCH, OCR

root = LAB / "p2"
sums = {}


def add(path, name):
    with path.open("rb") as f:
        sums[name] = hashlib.file_digest(f, "sha256").hexdigest()
    archive.add(path, name, recursive=False)


with tarfile.open(root / "det.tar", "w") as archive:
    for version, folder in [("base", "linux-ocr"), ("candidate", "new-ocr")]:
        for f in (root / folder).iterdir():
            if f.is_file() and f.suffix != ".pdb":
                add(f, f"{version}/ocr/{f.name}")
    add(BENCH / "OcrCpu/reference/run.py", "det/ort.py")
    add(OCR / "models/det.onnx", "det/det.onnx")
    for turn in range(4):
        items = []
        for line in (LAB / f"det-{turn}.jsonl").read_bytes().splitlines():
            row = json.loads(line)
            tensor = Path(row["path"])
            name = "det/" + tensor.name
            if name not in sums:
                add(tensor, name)
            if sums[name] != row["sha256"]:
                raise ValueError(name)
            row["path"] = tensor.name
            items.append(json.dumps(row))
        manifest = root / f"det-{turn}.jsonl"
        manifest.write_text("\n".join(items) + "\n", encoding="utf8", newline="\n")
        add(manifest, "det/" + manifest.name)
    path = root / "det.sha256"
    path.write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(sums.items())),
                    encoding="utf8", newline="\n")
    archive.add(path, path.name)
print(len(sums), (root / "det.tar").stat().st_size)
