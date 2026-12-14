"""Run paired CPU benchmarks against two package consumers, or verify saved samples."""
import argparse
import csv
import ctypes
import hashlib
import io
import math
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

cases = {"hello": (1, 10), "pair": (2, 3), "medium": (1, 1), "limit": (1, 1), "retrieval": (24, 1)}
columns = "case,batch,length,sample,ms,allocated,workspace,maxabs,min_cos,top1,sha256".split(",")


def reference(model, folder):
    import numpy as np
    import onnxruntime as ort

    if os.name == "nt" and "ONNX_BENCH_AFFINITY" in os.environ:
        mask = int(os.environ["ONNX_BENCH_AFFINITY"])
        if not ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(mask)):
            raise OSError("Cannot set affinity for ORT")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(columns)
    for name, (batch, warmups) in cases.items():
        inputs = {key: np.fromfile(folder / f"{name}.{key}", dtype="<i8").reshape(batch, -1)
                  for key in ("input_ids", "attention_mask", "token_type_ids")}
        for _ in range(warmups):
            session.run(None, inputs)
        times = []
        for _ in range(warmups * 3):
            start = time.perf_counter_ns()
            result = session.run(None, inputs)[0]
            times.append((time.perf_counter_ns() - start) / 1e6)
        raw = result.tobytes()
        if raw != (folder / f"{name}.f32").read_bytes():
            raise ValueError(f"ORT {ort.__version__} differs from frozen {name}")
        for i, ms in enumerate(times, 1):
            writer.writerow([name, batch, inputs["input_ids"].shape[1], i, f"{ms:.4f}",
                             "", "", "", "", "", hashlib.sha256(raw).hexdigest().upper()])


def run(args):
    env = dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="1")
    if args.max_cpu is not None:
        import psutil
        if not 0 < args.max_cpu <= 100:
            raise ValueError("--max-cpu must be a percentage in (0,100]")

    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["model", "runtime", "version", "mode", "process", *columns])

        def collect(model, runtime, version, mode, process, command):
            deadline = time.monotonic() + 600
            while True:
                if time.monotonic() > deadline:
                    raise TimeoutError("System load remained high for this measurement.")
                if args.max_cpu is not None:
                    if psutil.cpu_percent(interval=.5) > args.max_cpu:
                        continue
                    psutil.cpu_percent()
                p = subprocess.run(command, capture_output=True, text=True, env=env, timeout=120)
                if p.returncode:
                    raise RuntimeError(f"{command}: {p.stderr}")
                if args.max_cpu is None:
                    break
                load = psutil.cpu_percent()
                print(model, runtime, version, mode, process, "CPU %", load, flush=True)
                if load <= args.max_cpu:
                    break
                print("Retrying entire process due to system load", flush=True)
            rows = list(csv.reader(io.StringIO(p.stdout)))
            if not rows or rows[0] != columns or len(rows) != 49:
                raise ValueError(p.stdout)
            for row in rows[1:]:
                writer.writerow([model, runtime, version, mode, process, *row])
            stream.flush()
            print(model, runtime, version, mode, process, flush=True)

        for model, path, folder in [("bge", *args.bge), ("mini", *args.mini)]:
            for runtime, old, new, order in [("jit", *args.jit, "ABBA"), ("aot", *args.aot, "AB")]:
                for process, first in enumerate(order, 1):
                    if runtime == "jit":
                        collect(model, "ort", "R", "cpu", process,
                                [sys.executable, __file__, "reference", path, folder])
                    modes = ["fast", "packed"]
                    if process % 2 == 0:
                        modes.reverse()
                    for mode in modes:
                        for version in (first, "A" if first == "B" else "B"):
                            exe = old if version == "A" else new
                            collect(model, runtime, version, mode, process,
                                    [exe, "--encoder-sweep", model, path, folder, mode])


def summarize(path):
    times, hashes, sizes, shapes = (defaultdict(dict), defaultdict(set), defaultdict(set), defaultdict(set))
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            model, runtime, mode, version, name = (row[k] for k in ("model", "runtime", "mode", "version", "case"))
            key = model, name
            sample = int(row["process"]), int(row["sample"])
            group = times[model, runtime, mode, version, name]
            ms = float(row["ms"])
            if sample in group or not math.isfinite(ms) or ms <= 0 or int(row["batch"]) != cases[name][0]:
                raise ValueError(f"Invalid sample {row}")
            group[sample] = ms
            hashes[key, runtime == "ort"].add(bytes.fromhex(row["sha256"]))
            shapes[key].add(int(row["length"]))
            if runtime != "ort":
                sizes[key].add(int(row["workspace"]))
                if (int(row["allocated"]) or not (0 <= float(row["maxabs"]) <= .001 and
                        float(row["min_cos"]) > .99999) or name == "retrieval" and int(row["top1"]) != 12):
                    raise ValueError(f"Validation failed {row}")

    def median(model, runtime, mode, version, name):
        g = times.pop((model, runtime, mode, version, name))
        expected = {(p, i) for p in range(1, 3 if runtime == "aot" else 5)
                    for i in range(1, 3 * cases[name][1] + 1)}
        if g.keys() != expected:
            raise ValueError(f"Incomplete {model} {runtime} {mode} {version} {name}")
        return statistics.median(g.values())

    print("model,case,runtime,mode,A_ms,B_ms,ORT_ms,reduction_pct")
    for model in ["bge", "mini"]:
        for case in cases:
            key = model, case
            if (len(sizes[key]) != 1 or len(shapes[key]) != 1 or
                    any(len(hashes[key, ref]) != 1 or len(next(iter(hashes[key, ref]))) != 32
                        for ref in [False, True])):
                raise ValueError(f"Output or workspace changed {key}")
            ort = median(model, "ort", "cpu", "R", case)
            for runtime in ["jit", "aot"]:
                for mode in ["fast", "packed"]:
                    a, b = [median(model, runtime, mode, v, case) for v in "AB"]
                    print(f"{model},{case},{runtime},{mode},{a:.4f},{b:.4f},{ort:.4f},{100*(1-b/a):.2f}")
    if times:
        raise ValueError("Unexpected timing groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="command", required=True)
    ref = subs.add_parser("reference")
    ref.add_argument("model", type=Path)
    ref.add_argument("folder", type=Path)
    bench = subs.add_parser("run")
    bench.add_argument("--max-cpu", type=float, help="Retry busy processes above this system CPU percentage (requires psutil)")
    for name in ["bge", "mini", "jit", "aot"]:
        bench.add_argument("--" + name, nargs=2, type=Path, required=True)
    bench.add_argument("out", type=Path)
    subs.add_parser("summarize").add_argument("out", type=Path)
    options = parser.parse_args()
    if options.command == "reference":
        reference(options.model, options.folder)
    else:
        if options.command == "run":
            run(options)
        summarize(options.out)
