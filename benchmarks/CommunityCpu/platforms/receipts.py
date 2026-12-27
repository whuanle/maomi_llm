"""Record the binaries, wheels and models staged for the platform checks."""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matrix import LAB

root = LAB / "p2"
hashes = {}


def record(path, key):
    with path.open("rb") as stream:
        hashes[key] = hashlib.file_digest(stream, "sha256").hexdigest()


for folder in ("new-jit", "win-vision", "win-ocr", "avx2", "managed", "new-managed"):
    for file in (root / folder).iterdir():
        if file.suffix in (".dll", ".exe") and file.name.startswith(("Maomi.", "Embedding.", "Runner", "Microsoft.ML.")):
            record(file, f"windows/{folder}/{file.name}")
for folder in (root / "files.sha256", root / "det.sha256", *root.glob("delta-*.sha256")):
    for line in folder.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name == "marian.gguf":
            name = "marian-f32.gguf"
        if name.startswith(("base/", "candidate/")):
            if not Path(name).name.startswith(("Maomi.", "Runner", "Embedding.", "libonnxruntime", "Microsoft.ML.")):
                continue
        elif not name.startswith(("wheels/", "queries/")) and not name.endswith((".onnx", ".gguf", ".safetensors")):
            continue
        hashes["linux/" + name] = digest
record(Path(__file__).resolve().parents[2] / "OcrCpu/reference/run.py", "linux/det/ort.py")
target = Path(__file__).with_name("binaries.sha256")
target.write_text("".join(f"{digest}  {key}\n" for key, digest in sorted(hashes.items())),
                  encoding="utf8", newline="\n")
