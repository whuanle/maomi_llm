"""Package public models, frozen inputs and self-contained linux-x64 runners for the AMD lab."""
import argparse
import hashlib
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matrix import BENCH, LAB, MODELS, VISION
from translation import REF, WEIGHTS

sys.path.insert(0, str(BENCH / "Embedding.Cpu"))
from run import lab, mini, models, root

parser = argparse.ArgumentParser()
parser.add_argument("--filtered", type=Path, required=True, help="round10 filtered Runner bin directory")
args = parser.parse_args()
out = LAB / "p2"
out.mkdir(exist_ok=True)
receipts = {}


def add(path, target):
    with path.open("rb") as stream:
        receipts[target] = hashlib.file_digest(stream, "sha256").hexdigest()
    archive.add(path, arcname=target, recursive=False)


with tarfile.open(out / "linux.tar", "w") as archive:
    for app in ("embed", "mt", "vision"):
        for path in (out / ("linux-" + app)).iterdir():
            if path.is_file() and path.suffix != ".pdb":
                add(path, f"base/{app}/{path.name}")
    runner = {"mt": "Runner.dll", "vision": "Maomi.LLM.VisionCpu.dll", "embed": "Embedding.Cpu.dll"}
    for app, directory in [("mt", args.filtered), ("vision", out / "new-vision"), ("embed", out / "new-embed")]:
        if not (directory / runner[app]).is_file():
            raise FileNotFoundError(directory)
        for path in directory.glob("*.dll"):
            baseline = out / ("linux-" + app) / path.name
            if baseline.is_file() and path.read_bytes() != baseline.read_bytes():
                add(path, f"candidate/{app}/{path.name}")
    for folder in (out / "wheels", Path("G:/mt-lab/linux/wheels")):
        for wheel in folder.glob("*.whl"):
            add(wheel, "wheels/" + wheel.name)
    for name in ("converted_batch", "converted_cpu", "batch_ct2", "ct2", "hf_cpu", "corpus"):
        add(REF / (name + ".py"), f"translation/{name}.py")
    for name in ("dev", "warmup"):
        add(REF / f"data/{name}.en-zh.jsonl", f"translation/data/{name}.en-zh.jsonl")
    add(REF / "conversion/marian-float32.json", "translation/conversion/marian-float32.json")
    for path in Path("G:/mt-lab/ref/converted/marian-float32").iterdir():
        add(path, "marian-float32/" + path.name)
    for name in ("source.spm", "target.spm"):
        add(MODELS / "opus-mt-en-zh" / name, "opus-mt-en-zh/" + name)
    add(WEIGHTS["marian"], "marian-f32.gguf")
    for name in ("prepare", "run", "reference", "refmemory"):
        add(BENCH / f"Embedding.Cpu/{name}.py", f"embedding/{name}.py")
    for index, model in enumerate(models[:6]):
        for path in (root / model).iterdir():
            if path.suffix in (".txt", ".json", ".model", ".safetensors"):
                add(path, f"models/{model}/{path.name}")
        if index == 1:
            add(mini / "onnx/model.onnx", "onnx/model.onnx")
        else:
            add(lab / (model + ".onnx"), model + ".onnx")
        for turn in range(3):
            add(LAB / "embedding" / model / f"query1/maomi-{turn}/input.tsv", f"queries/{model}-{turn}.tsv")
    for name in ("yolov8n.onnx", "meta.json", "labels.txt"):
        add(VISION / "yolov8n" / name, "yolov8n/" + name)
    images = set()
    for name in ("warm0", "test0", "test1", "test2"):
        path = VISION / f"coco/{name}.txt"
        add(path, f"coco/{name}.txt")
        images.update(path.read_text().splitlines()[:100])
    for image in sorted(images):
        add(VISION / "coco/val2017" / image, "coco/val2017/" + image)
    sums = out / "files.sha256"
    sums.write_text("".join(f"{digest}  {path}\n" for path, digest in sorted(receipts.items())),
                    encoding="utf8", newline="\n")
    archive.add(sums, arcname=sums.name)
print(len(receipts), (out / "linux.tar").stat().st_size)
