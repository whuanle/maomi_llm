"""Offline verification against the original ONNX. Run after all timed tests."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def decode(values, labels):
    if values.shape != (1, 40, len(labels)) or not np.isfinite(values).all():
        raise ValueError("Unexpected recognizer output")
    ids = values[0].argmax(-1)
    steps = [i for i, c in enumerate(ids) if c and (i == 0 or ids[i - 1] != c)]
    text = "".join(labels[ids[t]] for t in steps)
    scores = [float(values[0, t, ids[t]]) for t in steps]
    return text, sum(scores) / len(scores) if scores else 0.0


def verify(args, version, model, dictionary):
    data = args.fast / "data"
    rows = (data / "rows.tsv").read_text(encoding="utf-8").splitlines()
    if (
        len(rows) != 176
        or (args.strict / "data/rows.tsv").read_bytes()
        != (data / "rows.tsv").read_bytes()
    ):
        raise ValueError("Different corpora")
    configurations = [
        ("strict", args.strict, "maomi"),
        ("fp32", args.fast, "maomi"),
        ("simd", args.fast, "simd"),
    ]
    predictions = {}
    for key, folder, engine in configurations:
        run = json.loads((folder / version / f"full-{engine}.json").read_bytes())
        if run["fp32"] != (key == "fp32") or len(run["outputs"]) != len(rows):
            raise ValueError("Incorrect benchmark mode")
        predictions[key] = run["outputs"]
    labels = (
        [""]
        + dictionary.read_text(encoding="utf-8-sig").rstrip("\n").split("\n")
        + [" "]
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(model), options, providers=["CPUExecutionProvider"]
    )
    name = session.get_inputs()[0].name
    checks = []
    for index, item in enumerate(rows):
        key, w, h, truth, digest = item.split("\t")
        raw = (data / f"{key}.rgb").read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Pixel hash mismatch for {key}")
        pixels = (
            np.frombuffer(raw, np.uint8).reshape(int(h), int(w), 3)[:, :, ::-1].copy()
        )
        x = np.zeros((1, 3, 48, 320), np.float32)
        width = math.ceil(int(w) * 48 / int(h))
        resized = cv2.resize(pixels, (width, 48), interpolation=cv2.INTER_LINEAR)
        x[0, :, :, :width] = (resized.astype(np.float32) / 255 * 2 - 1).transpose(
            2, 0, 1
        )
        text, score = decode(session.run(None, {name: x})[0], labels)
        result = dict(id=key, truth=truth, onnx=text, onnx_score=score)
        for mode, entries in predictions.items():
            entry = entries[index]
            if entry["Id"] != key:
                raise ValueError("Misaligned benchmark output")
            result[mode] = entry["Text"]
            result[mode + "_score"] = entry["Score"]
            result[mode + "_error"] = abs(score - entry["Score"])
        checks.append(result)
    with (args.fast / version / "reference.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(checks[0]))
        writer.writeheader()
        writer.writerows(checks)
    for mode in predictions:
        matching = sum(row[mode] == row["onnx"] for row in checks)
        errors = [r[mode + "_error"] for r in checks]
        print(
            version,
            mode,
            matching,
            "max",
            max(errors),
            "mean",
            sum(errors) / len(errors),
        )
    if any(row["strict"] != row["fp32"] for row in checks):
        raise ValueError("Text drift between accumulation modes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("fast", "strict", "v5", "simd"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    print("ORT", ort.__version__, "OpenCV", cv2.__version__)
    verify(args, "v5", args.v5 / "original.onnx", args.fast / "dict.txt")
    verify(
        args, "v6", args.simd / "models/rec.onnx", args.simd / "models/ppocr_keys.txt"
    )
