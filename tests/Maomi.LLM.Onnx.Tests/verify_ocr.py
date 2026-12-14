"""Compare native ONNX inference with ORT on the fixed OCR corpus."""

import csv
import hashlib
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def decode(output, labels):
    ids = output.argmax(-1)
    steps = [i for i, c in enumerate(ids) if c and (i == 0 or ids[i - 1] != c)]
    text = "".join(labels[ids[i]] for i in steps)
    score = sum(float(output[i, ids[i]]) for i in steps) / max(1, len(steps))
    return text, score


def verify(app, folder, version, dictionary, out, count):
    labels = (
        [""]
        + dictionary.read_text(encoding="utf-8-sig").rstrip("\n").split("\n")
        + [" "]
    )
    model = folder / "original.onnx"
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    x = np.memmap(out / "input.bin", dtype="<f4", mode="r", shape=(count, 3, 48, 320))
    shape = (count, 40, len(labels))
    static = folder / ("static-48x320.onnx" if version == "v5" else "v6-static.onnx")
    for name, source, args in [
        ("strict", model, []),
        ("fp32", model, ["--fast"]),
        ("static", static, []),
    ]:
        session = ort.InferenceSession(
            str(source), options, providers=["CPUExecutionProvider"]
        )
        disabled = ort.SessionOptions()
        disabled.intra_op_num_threads = disabled.inter_op_num_threads = 1
        disabled.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        plain = ort.InferenceSession(
            str(source), disabled, providers=["CPUExecutionProvider"]
        )
        dest = out / f"{version}-{name}.bin"
        subprocess.run([app, source, out / "input.bin", dest, *args], check=True)
        if dest.stat().st_size != math.prod(shape) * 4:
            raise ValueError("Output size mismatch")
        result = np.memmap(dest, dtype="<f4", mode="r", shape=shape)
        rows = []
        for i in range(count):
            feed = {session.get_inputs()[0].name: x[i : i + 1]}
            oracle = session.run(None, feed)[0][0]
            if (
                oracle.shape != shape[1:]
                or not np.isfinite(oracle).all()
                or not np.isfinite(result[i]).all()
            ):
                raise ValueError("Invalid output shape or values")
            diff = np.abs(oracle - result[i])
            drift = float(np.abs(oracle - plain.run(None, feed)[0][0]).max())
            a, p = decode(oracle, labels)
            b, q = decode(result[i], labels)
            rows.append((i, a == b, float(diff.max()), abs(p - q), drift))
        with (out / f"{version}-{name}.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "row",
                    "same_text",
                    "max_abs_probability",
                    "score_delta",
                    "ort_optimization_delta",
                ]
            )
            writer.writerows(rows)
        print(
            version,
            name,
            "matched",
            sum(r[1] for r in rows),
            "max_abs",
            max(r[2] for r in rows),
            "max_score_delta",
            max(r[3] for r in rows),
            "over_1e-4",
            sum(r[2] > 1e-4 for r in rows),
            "ort_optimization_delta",
            max(r[4] for r in rows),
            flush=True,
        )
        if not all(r[1] and r[2] <= 1e-4 for r in rows):
            print("Check numerical deviations", version, name, flush=True)
            failures.append((version, name))


if __name__ == "__main__":
    app, v5, v6, data, simd, out = map(Path, sys.argv[1:])
    out.mkdir(parents=True, exist_ok=False)
    records = (data / "data/rows.tsv").read_text(encoding="utf-8").splitlines()
    if len(records) != 176:
        raise ValueError("Expected 176 rows")
    with (out / "input.bin").open("wb") as handle:
        for row in records:
            key, w, h, _, digest = row.split("\t")
            raw = (data / f"data/{key}.rgb").read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(key)
            rgb = np.frombuffer(raw, np.uint8).reshape(int(h), int(w), 3)
            width = math.ceil(int(w) * 48 / int(h))
            bgr = cv2.resize(
                rgb[:, :, ::-1], (width, 48), interpolation=cv2.INTER_LINEAR
            )
            tensor = np.zeros((3, 48, 320), np.float32)
            tensor[:, :, :width] = (bgr.astype(np.float32) / 255 * 2 - 1).transpose(
                2, 0, 1
            )
            tensor.tofile(handle)
    failures = []
    verify(app, v5, "v5", data / "dict.txt", out, len(records))
    verify(app, v6, "v6", simd / "models/ppocr_keys.txt", out, len(records))
    if failures:
        raise ValueError(failures)
