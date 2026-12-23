"""Build a deterministic 2x derivative of annotated COCO photographs for IDCT checks."""
import csv
import hashlib
from pathlib import Path
from PIL import Image, __version__

source = Path("artifacts/coco")
target = Path("artifacts/large-jpeg")
(target / "val2017").mkdir(exist_ok=True, parents=True)
files = (source / "test0.txt").read_text().splitlines()[:500]
warm = (source / "warm0.txt").read_text().splitlines()
(target / "warm0.txt").write_text("\n".join(warm) + "\n")
(target / "test0.txt").write_text("\n".join(files) + "\n")
with (target / "manifest.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["file", "split", "width", "height", "original_sha256", "derived_sha256", "pillow"])
    for name in warm + files:
        original = source / "val2017" / name
        result = target / "val2017" / name
        with Image.open(original) as frame:
            size = frame.width * 2, frame.height * 2
            frame.convert("RGB").resize(size, Image.Resampling.BICUBIC).save(
                result, quality=95, subsampling=2, optimize=False, progressive=False)
        writer.writerow([name, "warm" if name in warm else "test", *size,
                         hashlib.sha256(original.read_bytes()).hexdigest(),
                         hashlib.sha256(result.read_bytes()).hexdigest(), __version__])
