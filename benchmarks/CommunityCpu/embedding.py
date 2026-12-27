"""Measure single queries and four independent text requests on one loaded model."""
import base64
import csv
import json
import site
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__" and sys.argv[1:2] == ["ref"]:
    # Only share the missing wheels. Other host packages may target a different torch ABI.
    sys.path.append(site.getusersitepackages())
    try:
        import psutil
        import tokenizers
    finally:
        sys.path.pop()
else:
    import psutil

from matrix import ASSETS, BENCH, CPUS, HERE, LAB, OCR, rotate, run

sys.path.insert(0, str(BENCH / "Embedding.Cpu"))
from run import lab, models, read, root

REFERENCE_PY = OCR / "reference/venv/Scripts/python.exe"
MODERN_PY = ASSETS / "embedding-community-current-20261209/reference-venv/Scripts/python.exe"


def native(dest, model, mode, turn, workers, packed):
    rows = [("warm", text) for _, text in read(model, "warm")] + read(model, mode, turn)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "input.tsv").open("w") as file:
        for key, text in rows:
            print(key, base64.b64encode(text.encode()).decode(), sep="\t", file=file)
    args = ["dotnet", LAB / "embed/Embedding.Cpu.dll", model, root / model / "model.safetensors",
            dest / "input.tsv", workers, workers, dest / "output", "55"]
    if packed:
        args.append("packed")
    if dest.parent.name == "batch8":
        args.append("batch")
    run(dest, args, DOTNET_ReadyToRun="0")


def reference(dest, model, mode, turn, workers, engine, inputs=None):
    from reference import Reference, path
    import numpy as np

    threads = 4 // workers
    if inputs is not None:
        import importlib
        warm, data = [], []
        for line in inputs.read_text().splitlines():
            key, text = line.split("\t")
            (warm if key == "warm" else data).append((key, base64.b64decode(text).decode()))
        start = time.perf_counter()
        importlib.import_module({"ov": "openvino", "ort": "onnxruntime"}[engine])
        setup_ms = 1000 * (time.perf_counter() - start)
    start = time.perf_counter()
    if engine == "ov":
        import openvino as ov
        from tokenizers import Tokenizer
        import threading

        class OvEncoder(Reference):
            def __init__(self):
                self.m = model
                self.engine = "ort"  # reuse the identical numpy pooling in Reference.forward
                self.tok = Tokenizer.from_file(str(root / model / "tokenizer.json"))
                self.tok.no_padding()
                self.tok.no_truncation()
                self.graph = ov.Core().compile_model(str(path(model)), "CPU", {
                    "INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": 4,
                    "NUM_STREAMS": workers, "ENABLE_CPU_PINNING": False})
                self.names = [x.any_name for x in self.graph.inputs]
                self.net = self
                self.local = threading.local()

            def run(self, outputs, args):
                if not hasattr(self.local, "request"):
                    self.local.request = self.graph.create_infer_request()
                return [self.local.request.infer(args, share_inputs=True, share_outputs=True)[0]]

        encoder = OvEncoder()
    else:
        encoder = Reference(model, engine, threads)
    load_ms = 1000 * (time.perf_counter() - start)
    if inputs is None:
        warm = read(model, "warm")
        data = read(model, mode, turn)
    start = time.perf_counter()
    first_vector, first_tokens, first_truncated = encoder.infer([warm[0][1]])
    first_ms = 1000 * (time.perf_counter() - start)
    if inputs is not None:
        first_ticks = time.time_ns() // 100
        warm = warm[1:]

    def one(item):
        key, text = item
        begin = time.perf_counter()
        output, tokens, trunc = encoder.infer([text])
        end = time.perf_counter()
        return (key, len(tokens[0]), trunc[0], (begin-start)*1000, (end-start)*1000, output.shape[1]), output[0]

    def batch(group):
        begin = time.perf_counter()
        output, tokens, trunc = encoder.infer([text for _, text in group])
        end = time.perf_counter()
        return [((key, len(tokens[i]), trunc[i], (begin-start)*1000, (end-start)*1000, output.shape[1]),
                 output[i]) for i, (key, _) in enumerate(group)]

    if dest.parent.name == "batch8":
        batch(warm[:8])
        cpu = time.process_time()
        start = time.perf_counter()
        results = [row for i in range(0, len(data), 8) for row in batch(data[i:i+8])]
        elapsed = 1000 * (time.perf_counter() - start)
        used = 1000 * (time.process_time() - cpu)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, warm))
            cpu = time.process_time()
            start = time.perf_counter()
            results = list(pool.map(one, data))
            elapsed = 1000 * (time.perf_counter() - start)
            used = 1000 * (time.process_time() - cpu)
    mem = psutil.Process().memory_info()
    if sys.platform == "linux":
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    else:
        peak = mem.peak_wset / 2**20
    if inputs is not None:
        first_vector.astype("<f4").tofile(dest / "output.first.bin")
        with (dest / "output.startup.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["setupMs", "loadMs", "sessionsMs", "first", "firstUtcTicks", "tokens", "truncated", "dim"])
            # Reference constructs the tokenizer and the inference session in one call.
            writer.writerow([setup_ms, load_ms, "", first_ms, first_ticks, len(first_tokens[0]),
                             first_truncated[0], first_vector.shape[1]])
    (dest / "summary.json").write_text(json.dumps(dict(ms=elapsed, cpu=used, loadMs=load_ms,
        first=first_ms, peak=peak, steady=mem.rss / 2**20)))
    with (dest / "output.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["key", "tokens", "truncated", "start", "end", "dim"])
        writer.writerows(row for row, _ in results)
    np.stack([v for _, v in results]).astype("<f4").tofile(dest / "output.bin")


def series(indices, batch=False):
    for index in indices:
        model = models[index]
        workloads = [("query", 1), ("query", 4), ("doc", 4)] if index < 6 else [("query", 4)]
        if batch:
            workloads = [("query", 1)]
        for mode, workers in workloads:
            engines = ["maomi", "ort", "ov"] if index < 6 else ["maomi", "torch"]
            if index in (0, 1) and workers == 1 and not batch:
                engines.extend(["default", "torch"])
            for turn in range(3):
                for engine in rotate(engines, turn):
                    scenario = "batch8" if batch else f"{mode}{workers}"
                    dest = LAB / "embedding" / model / scenario / f"{engine}-{turn}"
                    if engine in ("maomi", "default"):
                        native(dest, model, mode, turn, workers, engine == "maomi")
                    else:
                        python = sys.executable if engine == "torch" else REFERENCE_PY
                        modern = index in (8, 9)
                        if modern:
                            python = MODERN_PY
                        run(dest, [python, "-B", HERE / "embedding.py", "ref", dest, model, mode,
                                   turn, workers, engine], PYTHONPATH="" if modern else str(lab / "py"))


if __name__ == "__main__":
    psutil.Process().cpu_affinity(CPUS)
    if sys.argv[1] == "ref":
        _, _, folder, name, workload, cycle, count, backend, *inputs = sys.argv
        reference(Path(folder), name, workload, int(cycle), int(count), backend, *map(Path, inputs))
    elif sys.argv[1] == "batch":
        series([0, 1, 2, 4, 5], batch=True)
    else:
        series(map(int, sys.argv[1:]))
