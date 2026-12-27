"""Serial CPU comparisons. Launch from the repository root after building the runners."""
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
LAB = Path(os.getenv("CPU_LAB", "G:/community-cpu-1227"))
VISION = Path(os.getenv("VISION_ASSETS", "G:/maomi-vision/artifacts"))
OCR = Path(os.getenv("OCR_ASSETS", "F:/workspace/maomi_llm_ocr_cpu/artifacts/ocr-cpu"))
ASSETS = Path(os.getenv("MT_ASSETS", "F:/workspace/maomi_llm/artifacts"))
MODELS = Path(os.getenv("MT_MODELS", "G:/models/maomi-bench"))
CPUS = [0, 2, 4, 6]
ENV = dict(os.environ, DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0",
           OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1")


def run(dest, args, **env):
    dest.mkdir(parents=True, exist_ok=True)
    command = list(map(str, args))
    identity = dict(args=command, overrides=env, cpus=CPUS)
    receipt = dest / "command.json"
    if (dest / "done").exists():
        if json.loads(receipt.read_bytes()) != identity:
            raise ValueError(dest)
        return
    print(time.strftime("%H:%M:%S"), dest.relative_to(LAB), flush=True)
    receipt.write_text(json.dumps(identity, indent=2))
    with (dest / "run.log").open("wb") as log:
        result = subprocess.run(command, env=ENV | env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        print((dest / "run.log").read_bytes()[-1400:].decode(errors="replace"), flush=True)
        result.check_returncode()
    (dest / "done").touch()


def rotate(engines, turn):
    offset = turn % len(engines)
    return engines[offset:] + engines[:offset]


def vision():
    for turn in range(3):
        for engine in rotate(["managed", "ort"], turn):
            dest = LAB / "yolo" / f"{engine}-{turn}"
            run(dest, ["dotnet", LAB / "vision/Maomi.LLM.VisionCpu.dll", VISION / "yolov8n",
                       VISION / "coco", f"test{turn}.txt", dest, engine, 4, 1, 100, .25, .45, "skia"])


def ocr():
    for turn in [0, 1, 2, 3]:
        for mode in ("rec", "det"):
            dump = turn == 3
            source = OCR / mode
            manifest = LAB / f"{mode}-{turn}.jsonl"
            rows = [json.loads(line) for line in (source / "manifest.jsonl").read_bytes().splitlines()]
            rng = random.Random(1227 + turn)
            with manifest.open("w", encoding="utf8") as file:
                for split in ("warm", "test"):
                    subset = [row for row in rows if row["split"] == split]
                    rng.shuffle(subset)
                    for row in subset:
                        row["path"] = str(source / row["path"])
                        print(json.dumps(row), file=file)
            for engine in rotate(["maomi", "ort", "ov", "paddle"], turn):
                dest = LAB / mode / f"{engine}-{turn}"
                if engine == "maomi":
                    run(dest, ["dotnet", BENCH.parent / "artifacts/ocr-cpu/community-1227/Runner.dll",
                               mode + "-net", manifest, "test", dest, OCR / "models/v4.gguf",
                               OCR / "models/det.onnx", 4, True, "v4"], OCR_DUMP=str(int(dump)),
                        OCR_MIN_WORKERS="1")
                    continue
                rec = mode == "rec"
                ref = OCR / "reference"
                folder = "venv"
                model = ASSETS / "model-research/ocr/rec-static.onnx" if rec else OCR / "models/det.onnx"
                if engine == "paddle":
                    folder = "paddle26" if rec else "paddle32"
                    model = ref / ("ch_PP-OCRv4_rec_infer" if rec else "v6det")
                args = [ref / folder / "Scripts/python.exe", BENCH / "OcrCpu/reference/run.py",
                        "--engine", engine, "--out", dest, "--manifest", manifest, "--model", model,
                        "--workers", 4, "--threads", 1, "--cpus", "0,2,4,6", "--round", turn,
                        "--split", "test", "--dump" if dump else "--reuse"]
                if engine == "ov":
                    args.append("--ov-static")
                if rec:
                    args.extend(["--dictionary", ASSETS / "model-research/ocr/ctc-characters.json"])
                run(dest, args)


if __name__ == "__main__":
    psutil.Process().cpu_affinity(CPUS)
    for name in sys.argv[1:]:
        {"vision": vision, "ocr": ocr}[name]()
