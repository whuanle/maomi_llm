"""Check every Top1 class and FP32 score against the full ONNX output."""
from pathlib import Path
import csv
import subprocess
import sys
import numpy as np


def run(app, model, tag, inputs, dest, reference, writer, static):
    cols = 18385 if tag == "v5" else 6906
    name = tag + ("-static" if static else "")
    inputs_file = inputs / "input.bin"
    shape = (176, 40, cols)
    if reference is None:
        full_file = dest / f"{name}-full.bin"
        subprocess.run([app, model, inputs_file, full_file, "--fast"], check=True)
    else:
        full_file = reference / f"{name}-full.bin"
    full = np.memmap(full_file, dtype="<f4", mode="r", shape=shape)
    if full_file.stat().st_size != full.nbytes or not np.isfinite(full).all():
        raise ValueError("Invalid reference tensor")
    ids = np.argmax(full, axis=-1)
    values = np.take_along_axis(full, ids[..., None], axis=-1)[..., 0]
    for blank in (False, True):
        mode = "blank" if blank else "top1"
        file = dest / f"{name}-{mode}.bin"
        subprocess.run([app, model, inputs_file, file, "--top1", "--fast"] +
                       (["--blank"] if blank else []), check=True)
        data = np.fromfile(file, dtype=[("id", "<i4", 40), ("score", "<f4", 40)])
        if len(data) != len(ids) or file.stat().st_size != data.nbytes:
            raise ValueError("Invalid Top1 result size")
        expected = np.where(ids == 0, np.float32(0), values) if blank else values
        wrong = data["id"] != ids
        scores = data["score"].copy()
        different = scores.view("<u4") != expected.view("<u4")
        writer.writerow([name, mode, ids.size, (ids == 0).sum(), wrong.sum(),
                         different.sum(), np.abs(scores - expected).max()])
        if wrong.any() or different.any():
            raise ValueError(f"{name} {mode}: {wrong.sum()} ids, {different.sum()} scores differ")


if __name__ == "__main__":
    app, v5, v6, inputs, dest = map(Path, sys.argv[1:6])
    reference = Path(sys.argv[6]) if len(sys.argv) > 6 else None
    dest.mkdir(parents=True, exist_ok=False)
    with (dest / "checks.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "mode", "steps", "blank_steps", "wrong_class", "wrong_score_bits", "max_abs"])
        for tag, folder, static in [("v5", v5, "static-48x320.onnx"), ("v6", v6, "v6-static.onnx")]:
            run(app, folder / "original.onnx", tag, inputs, dest, reference, writer, False)
            run(app, folder / static, tag, inputs, dest, reference, writer, True)
