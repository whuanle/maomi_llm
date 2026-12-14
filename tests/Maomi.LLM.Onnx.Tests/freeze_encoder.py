"""Offline CPU reference runner shared by the frozen encoder tests."""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

dataset = Path(__file__).parent / "Fixtures/retrieval-dataset.json"


def check(path, expected):
    data = path.read_bytes()
    if path == dataset:
        data = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected asset: {path}")


def retrieval_texts():
    check(dataset, "d6fef89b687641de3659aaac6a37b5b39ffc1bd51361b6c2c94004f16251e68f")
    corpus = json.loads(dataset.read_text(encoding="utf8"))
    retrieval = corpus["documents"] + [q["text"] for q in corpus["queries"]]
    if [q["relevant"] for q in corpus["queries"]] != [[i] for i in range(12)]:
        raise ValueError("Unexpected retrieval mapping")
    return retrieval


def freeze(model, out, retrieval, samples):
    out.mkdir(parents=True, exist_ok=True)
    if os.name == "nt" and "ONNX_BENCH_AFFINITY" in os.environ:
        import ctypes
        if not ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(int(os.environ["ONNX_BENCH_AFFINITY"]))):
            raise OSError("Cannot pin reference process")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    (out / "texts.txt").write_text("\n".join(retrieval), encoding="utf8")
    print("case,batch,length,ort_ms_1,ort_ms_2,ort_ms_3,sha256")
    for label, batch in samples.items():
        length = max(len(x.ids) for x in batch)
        for encoded in batch:
            encoded.pad(length)
        feed = {key: np.array([getattr(x, field) for x in batch], dtype="<i8")
                for key, field in [("input_ids", "ids"), ("attention_mask", "attention_mask"), ("token_type_ids", "type_ids")]}
        for key, values in feed.items():
            values.tofile(out / f"{label}.{key}")
        expected = session.run(None, feed)[0]
        if not np.isfinite(expected).all():
            raise ValueError("Nonfinite reference")
        expected.astype("<f4").tofile(out / f"{label}.f32")
        times = []
        for _ in range(3):
            start = time.perf_counter()
            session.run(None, feed)
            times.append(f"{(time.perf_counter() - start) * 1000:.4f}")
        print(label, len(batch), length, *times, hashlib.sha256(expected.tobytes()).hexdigest(), sep=",")
