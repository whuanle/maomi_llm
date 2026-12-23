"""Convert pinned F32 encoder/decoder checkpoints for CPU-only comparisons."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import psutil

from hf_cpu import ARTIFACTS, WEIGHTS, ROOT, identify, digest


def main(args):
    psutil.Process().cpu_affinity([12, 13, 14, 15])
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.artifacts / "model-research/translation/venv/Lib/site-packages"))
    sys.path.insert(0, str(args.artifacts / "marian-inference-migration/20261209-01a25999/community-native/research/plamo-dependencies-v1/runtime"))
    import torch
    import transformers
    import ctranslate2
    from ctranslate2.converters import TransformersConverter

    torch.set_num_threads(1)
    for model in args.models:
        args.model = model
        source, metadata = identify(args)
        destination = args.output / (model + "-" + args.dtype)
        receipt = args.receipts / (destination.name + ".json")
        if receipt.exists() and (destination / "model.bin").is_file():
            if digest(destination / "model.bin") == json.loads(receipt.read_bytes())["converted"]["model.bin"]:
                print("already verified", destination, flush=True)
                continue
            raise ValueError("Conversion output differs from receipt")
        start = time.perf_counter()
        converter = TransformersConverter(str(source), trust_remote_code=False)
        converter.convert(str(destination), quantization=args.dtype)
        files = {file.name: digest(file) for file in destination.iterdir() if file.is_file()}
        metadata.update(ctranslate2=ctranslate2.__version__, torch=torch.__version__,
                        transformers=transformers.__version__, converted=files,
                        dtype=args.dtype, seconds=time.perf_counter()-start)
        args.receipts.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")
        print(destination, metadata["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=["marian", "small100", "m2m100"])
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--output", type=Path, default=Path("G:/mt-lab/ref/converted"))
    parser.add_argument("--receipts", type=Path, default=ROOT / "conversion")
    parser.add_argument("--dtype", choices=["float32", "int8"], default="float32")
    main(parser.parse_args())
