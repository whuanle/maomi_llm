"""Inspect the exact CT2 CPU wheel, outside the timing runs. Keep shapes, omit addresses."""
from collections import Counter
import json
import os
import re
import subprocess
import sys

from series import LAB, MODELS, ROOT
from run import exclusive


def trace(model):
    code = """
import sys
import psutil
psutil.Process().cpu_affinity([0, 2, 4, 6])
import ctranslate2 as ct
model = ct.Translator(sys.argv[1], device="cpu", compute_type="float32", intra_threads=4, inter_threads=1)
print(ct.__version__, model.compute_type)
model.translate_batch([[sys.argv[2], "▁Hello", "</s>"]] * 8,
                      target_prefix=[["__zh__"]] * 8 if sys.argv[2] == "__en__" else None,
                      beam_size=1, max_decoding_length=3)
"""
    path = LAB / "ref/converted" / (model + "-float32")
    tag = {"marian": ">>cmn_Hans<<", "small100": "__zh__", "m2m100": "__en__"}[model]
    proc = subprocess.run([sys.executable, "-X", "utf8", "-c", code, path, tag], check=True,
                          env=dict(os.environ, CT2_VERBOSE="1", MKL_VERBOSE="1", OMP_NUM_THREADS="4",
                                   MKL_NUM_THREADS="4", OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE"),
                          capture_output=True)
    log = (proc.stdout + proc.stderr).decode("utf8", errors="replace").splitlines()
    shapes = Counter()
    for line in log:
        match = re.search(r"MKL_VERBOSE (SGEMM(?:_COMPUTE)?)\(([A-Z],[A-Z],\d+,\d+,\d+),.*NThr:(\d+)", line)
        if match:
            shapes["{}({}) threads={}".format(*match.groups())] += 1
    if not shapes or "4.9.3 float32" not in log:
        raise ValueError(f"Unexpected backend for {model}")
    info = [line.split("[info]")[-1].strip() for line in log if any(
        name in line for name in ("Selected ISA:", "SGEMM backend:", "Selected compute type:", "oneMKL "))]
    return dict(version="4.9.3", backend=info, calls=shapes)


if __name__ == "__main__":
    with exclusive():
        profiles = {model: trace(model) for model in ("marian", *MODELS[1:])}
    (ROOT / "backend.json").write_text(json.dumps(profiles, indent=2) + "\n", encoding="utf8")
