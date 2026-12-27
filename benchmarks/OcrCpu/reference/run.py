"""Replay frozen FP32 tensors. No image preprocessing, text decoding or disk I/O is timed."""

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--engine", choices=["ort", "ov", "paddle", "paddle-plain"], required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--dictionary", type=Path, help="JSON characters including blank and space")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpus", help="comma-separated logical CPU indices")
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--split", choices=["test", "tune"], default="test")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--threads", type=int, default=1, help="intra-op threads per worker")
    p.add_argument("--batch", type=int, default=1, help="only consecutive equal shapes, dynamic batch models")
    p.add_argument("--dump", action="store_true", help="save all probability tensors")
    p.add_argument("--reuse", action="store_true", help="timing only, discard output after inference")
    p.add_argument("--ov-static", action="store_true", help="specialize OV graph to one common NCHW input")
    p.add_argument("--ort-spin", choices=["default", "off", "bounded"], default="default")
    args = p.parse_args()
    if args.dump and args.reuse:
        p.error("--dump and --reuse are mutually exclusive")
    if min(args.threads, args.workers, args.batch) < 1:
        p.error("threads, workers and batch must be positive")
    return args


def load_engine(a, shape):
    if a.engine == "ort":
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = a.threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if a.ort_spin == "off":
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        elif a.ort_spin == "bounded":
            opts.add_session_config_entry("session.intra_op.spin_duration_us", "1000")
            opts.add_session_config_entry("session.intra_op.spin_backoff_max", "8")

        def create(session):
            name = session.get_inputs()[0].name
            if not a.reuse:
                return lambda x: session.run(None, {name: x})[0]
            # Each worker owns a binding even if multiple calls share one session.
            output = session.get_outputs()[0].name
            bindings = {}

            def run(x):
                if x.shape not in bindings:
                    io = session.io_binding()
                    io.bind_cpu_input(name, x)
                    io.bind_output(output, "cpu")
                    session.run_with_iobinding(io)
                    value = io.get_outputs()[0]
                    io.bind_ortvalue_output(output, value)
                    bindings[x.shape] = io, value.numpy()
                else:
                    io, _ = bindings[x.shape]
                    io.bind_cpu_input(name, x)
                    session.run_with_iobinding(io)
                return bindings[x.shape][1]

            return run

        # A one-thread ORT session can run on each calling thread without a native pool.
        sessions = [ort.InferenceSession(str(a.model), opts, providers=["CPUExecutionProvider"])
                    for _ in range(1 if a.threads == 1 else a.workers)]
        calls = [create(sessions[i % len(sessions)]) for i in range(a.workers)]
        return calls, dict(version=ort.__version__, spin=a.ort_spin, shared=a.threads == 1)

    if a.engine == "ov":
        import openvino as ov
        core = ov.Core()
        graph = core.read_model(str(a.model))
        if a.ov_static:
            if not shape:
                raise ValueError("--ov-static requires one common input shape")
            graph.reshape({0: shape})
        config = dict(INFERENCE_PRECISION_HINT="f32", INFERENCE_NUM_THREADS=a.workers * a.threads,
                      NUM_STREAMS=a.workers, ENABLE_CPU_PINNING=False,
                      PERFORMANCE_HINT="LATENCY" if a.workers == 1 else "THROUGHPUT")
        model = core.compile_model(graph, "CPU", config)

        def create():
            request = model.create_infer_request()
            return lambda x: request.infer({0: x}, share_inputs=True, share_outputs=a.reuse)[0]

        actual = {k: str(model.get_property(k)) for k in config}
        return [create() for _ in range(a.workers)], dict(version=ov.__version__, config=actual, static=a.ov_static)

    import paddle.inference as pi
    import paddle
    model = a.model / "inference.json"
    if not model.is_file():
        model = a.model / "inference.pdmodel"
    config = pi.Config(str(model), str(a.model / "inference.pdiparams"))
    config.disable_gpu()
    config.disable_glog_info()
    config.set_cpu_math_library_num_threads(a.threads)
    if a.engine == "paddle":
        config.enable_mkldnn()
        config.set_mkldnn_cache_capacity(10)
    else:
        config.disable_mkldnn()
    predictor = pi.create_predictor(config)

    def create(p):
        inp = p.get_input_handle(p.get_input_names()[0])
        out = p.get_output_handle(p.get_output_names()[0])

        def run(x):
            inp.copy_from_cpu(x)
            p.run()
            return out.copy_to_cpu()

        return run

    return [create(predictor)] + [create(predictor.clone()) for _ in range(a.workers - 1)], dict(
        version=paddle.__version__, onednn=config.mkldnn_enabled())


def load_data(a, np):
    items = []
    names = set()
    for line in a.manifest.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["split"] not in ("warm", a.split):
            continue
        x = np.fromfile(a.manifest.parent / row["path"], dtype="<f4").reshape(row["shape"])
        digest = hashlib.sha256(x).hexdigest()
        if "sha256" in row and row["sha256"].lower() != digest:
            raise ValueError(f"Hash mismatch: {row['id']}")
        if row["id"] in names or x.ndim != 4 or x.shape[:2] != (1, 3) or not np.isfinite(x).all():
            raise ValueError(f"Invalid tensor or duplicate ID: {row['id']}")
        names.add(row["id"])
        items.append((row, x, digest))
    warm = [i for i in items if i[0]["split"] == "warm"]
    test = [i for i in items if i[0]["split"] == a.split]
    if not warm or not test or set(i[2] for i in warm).intersection(i[2] for i in test):
        raise ValueError("Expected disjoint, nonempty warm and measured inputs")
    return warm, test


def groups(items, batch, np):
    i = 0
    while i < len(items):
        j = i + 1
        while j < min(i + batch, len(items)) and items[i][1].shape == items[j][1].shape:
            j += 1
        yield i, (items[i][1] if j == i + 1 else np.concatenate([x[1] for x in items[i:j]]))
        i = j


def cpu_ms(proc):
    t = proc.cpu_times()
    return (t.user + t.system) * 1000


def measure(a, calls, jobs, warm, proc):
    tic = time.perf_counter
    start = tic()
    first = calls[0](warm[0][1])
    first_ms = (tic() - start) * 1000
    del first
    results = [None] * len(jobs)
    ready = threading.Barrier(a.workers + 1, timeout=120)
    go = threading.Event()
    order = iter(enumerate(jobs))

    def loop(index):
        infer = calls[index]
        try:
            for _, x in warm:
                infer(x)
        except BaseException:
            ready.abort()
            raise
        ready.wait()
        if not go.wait(timeout=120):
            raise RuntimeError("No benchmark start signal")
        for i, (_, x) in order:  # CPython GIL protects next() on this iterator.
            start = tic()
            try:
                y = infer(x)
                if y.shape[0] != x.shape[0] or y.dtype.name != "float32":
                    raise ValueError(f"Unexpected output {y.shape} {y.dtype}")
                results[i] = (index, start, tic(), None if a.reuse else y, None)
            except Exception as e:
                results[i] = (index, start, tic(), None, str(e))

    with ThreadPoolExecutor(a.workers) as pool:
        futures = [pool.submit(loop, i) for i in range(a.workers)]
        try:
            ready.wait()
        except threading.BrokenBarrierError:
            for f in futures:
                if f.done() and not isinstance(f.exception(), threading.BrokenBarrierError):
                    f.result()
            raise
        rss = proc.memory_info().rss
        cpu = cpu_ms(proc)
        start = tic()
        go.set()
        for f in futures:
            f.result()
        wall = (tic() - start) * 1000
        cpu = cpu_ms(proc) - cpu
        mem = proc.memory_info()
    peak = getattr(mem, "peak_wset", None)
    if platform.system() == "Linux":
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return results, start, dict(first_ms=first_ms, wall_ms=wall, cpu_ms=cpu, cores=cpu / wall,
                                ready_rss=rss, end_rss=mem.rss, peak_rss=peak)


def decode(x, chars, np):
    choices = np.argmax(x, axis=1)
    mask = (choices != 0) & np.r_[True, choices[1:] != choices[:-1]]
    ids = choices[mask].tolist()
    scores = x[mask, choices[mask]].tolist()
    result = dict(ids=ids, scores=scores, confidence=float(np.float32(sum(scores) / max(1, len(scores)))))
    if chars:
        if len(chars) != x.shape[1]:
            raise ValueError("Dictionary size mismatch")
        result["text"] = "".join(chars[i] for i in ids)
    return result


def main():
    a = parse_args()
    proc = psutil.Process()
    if a.cpus:
        proc.cpu_affinity([int(x) for x in a.cpus.split(",")])
    cpus = proc.cpu_affinity()
    if a.workers * a.threads > len(cpus):
        raise ValueError("workers * threads exceeds CPU budget")
    os.environ.update(OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads),
                      OPENBLAS_NUM_THREADS="1", OPENVINO_TELEMETRY_DISABLED="1")
    import numpy as np

    warm, test = load_data(a, np)
    jobs = list(groups(test, a.batch, np))
    warm = list(groups(warm, a.batch, np))
    shapes = set(x.shape for _, x in jobs + warm)
    dictionary = a.dictionary
    if not dictionary and (a.model.parent / "ctc-characters.json").is_file():
        dictionary = a.model.parent / "ctc-characters.json"
    chars = json.loads(dictionary.read_text(encoding="utf-8-sig")) if dictionary else None
    files = [a.model] if a.model.is_file() else sorted(f for f in a.model.glob("inference.*")
                                                        if f.suffix in (".pdiparams", ".pdmodel", ".json"))
    hashes = {p.name: sha(p) for p in files}
    a.out.mkdir(exist_ok=True, parents=True)
    if (a.out / "summary.json").exists() or (a.out / "rows.jsonl").exists():
        raise FileExistsError("Use a new output directory")
    if a.dump:
        (a.out / "output").mkdir()
    start = time.perf_counter()
    calls, details = load_engine(a, next(iter(shapes)) if len(shapes) == 1 else None)
    load_ms = (time.perf_counter() - start) * 1000
    results, origin, summary = measure(a, calls, jobs, warm, proc)
    if proc.cpu_affinity() != cpus:
        raise RuntimeError("CPU affinity changed")
    latencies = []
    total_bytes = 0
    with (a.out / "rows.jsonl").open("w", encoding="utf-8") as f:
        for (offset, x), (worker, begin, end, y, error) in zip(jobs, results, strict=True):
            for j in range(x.shape[0]):
                i = offset + j
                sample, tensor, digest = test[i]
                row = dict(id=sample["id"], index=i, round=a.round, worker=worker, input_sha256=digest,
                           input_shape=tensor.shape, batch_first=offset, batch=x.shape[0], ms=(end - begin) * 1000,
                           start_ms=(begin - origin) * 1000, end_ms=(end - origin) * 1000, error=error)
                if y is not None:
                    out = np.ascontiguousarray(y[j:j+1])
                    total_bytes += out.nbytes
                    row.update(shape=out.shape, output_sha256=hashlib.sha256(out).hexdigest())
                    if not np.isfinite(out).all():
                        row["error"] = "Nonfinite output"
                    elif out.ndim == 3:
                        row.update(decode(out[0], chars, np))
                    if a.dump:
                        row["path"] = f"output/{i:06d}.bin"
                        out.tofile(a.out / row["path"])
                if row["error"] is None:
                    latencies.append(row["ms"])
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    latencies.sort()
    n = len(latencies)
    summary.update(engine=a.engine, reuse=a.reuse, details=details, round=a.round, split=a.split, model=hashes,
                   manifest_sha256=sha(a.manifest), dictionary_sha256=sha(dictionary) if dictionary else None,
                   python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
                   workers=a.workers, threads=a.threads, cpus=cpus, batch=a.batch, jobs=len(jobs),
                   load_with_import_ms=load_ms, count=len(test), success=n, failed=len(test)-n,
                   output_bytes=total_bytes, throughput=n * 1000 / summary["wall_ms"],
                   cpu_per_success_ms=summary["cpu_ms"] / n if n else None,
                   p50=statistics.median(latencies) if n else None,
                   p95=latencies[math.ceil(n * .95) - 1] if n else None,
                   p99=latencies[math.ceil(n * .99) - 1] if n else None)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))
    if n != len(test):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
