"""Single-client cross-model OCR comparison for Windows with Python 3 + psutil.
Each image is passed unchanged to the loopback llama.cpp server. Payload encoding
is excluded from HTTP latency. Server process CPU and memory exclude Python.
"""
import argparse
import base64
from contextlib import contextmanager
import hashlib
from http.client import HTTPConnection, HTTPException
import json
import math
import mimetypes
from pathlib import Path
import platform
import socket
import statistics
import subprocess
from time import perf_counter, sleep

import psutil


ARTIFACTS = Path(__file__).resolve().parents[4] / "maomi_llm/artifacts"
SERVER = ARTIFACTS / "jevos-reference/llama/llama-server.exe"
LANGUAGE = ARTIFACTS / "ocr-small/trials/lang.gguf"
VISION = ARTIFACTS / "ocr-small/trials/mmproj-Q8_0.gguf"
CORES = [2, 4, 6, 8]
HOST = "127.0.0.1"
MAX_TOKENS = 256


def request(port, body=None):
    client = HTTPConnection(HOST, port, timeout=180 if body else 2)
    try:
        if body:
            client.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        else:
            client.request("GET", "/health")
        response = client.getresponse()
        return response.status, json.loads(response.read())
    finally:
        client.close()


def payload(image, mime):
    data = base64.b64encode(image).decode("ascii")
    content = [
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
        {"type": "text", "text": "OCR:"},
    ]
    return json.dumps(dict(model="ocr", temperature=0, max_tokens=MAX_TOKENS,
                           seed=42, cache_prompt=False, stream=False,
                           messages=[{"role": "user", "content": content}])).encode()


@contextmanager
def server(out, local=False, reference=None, compact=False):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    command = [
        str(SERVER), "-m", str(LANGUAGE), "--mmproj", str(VISION),
        "--host", HOST, "--port", str(port), "--alias", "ocr",
        "-ngl", "0", "--device", "none", "--no-mmproj-offload", "--offline", "--no-webui",
        "--parallel", "1", "--ctx-size", "4096", "--threads", "4", "--threads-batch", "4",
        "--threads-http", "1", "--no-warmup", "--no-context-shift", "--cache-ram", "0",
        "--no-cache-prompt", "--cache-reuse", "0", "--no-cache-idle-slots",
    ]
    if local:
        command = ["dotnet", "G:/ocr-six/linehost/LineHost.dll",
                   str(Path("artifacts/ocr-cpu/models/v4.gguf").resolve()), str(port)]
    if reference:
        command = ["dotnet","G:/ocr-six/refline/bin/LineReference.dll",str(reference[1]),str(port),reference[0]]
    elif compact:
        command += ["--image-min-tokens","16","--image-max-tokens","64"]
    # The server inherits the mask at creation, before loading the model.
    driver = psutil.Process()
    original = driver.cpu_affinity()
    with (out / "server.log").open("xb") as log:
        driver.cpu_affinity(CORES)
        try:
            started = perf_counter()
            child = subprocess.Popen(command, cwd=out, stdout=log, stderr=subprocess.STDOUT)
        finally:
            driver.cpu_affinity(original)
        try:
            process = psutil.Process(child.pid)
            if process.cpu_affinity() != CORES:
                raise RuntimeError("Unexpected server affinity")
            while child.poll() is None and perf_counter() - started < 240:
                try:
                    status, result = request(port)
                    if status == 200 and result.get("status") == "ok":
                        break
                except (OSError, HTTPException):
                    pass
                sleep(0.1)
            else:
                raise RuntimeError(f"Startup failed, see {out / 'server.log'}")
            yield process, port, command, (perf_counter() - started) * 1000
        finally:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=10)


def read_manifest(path):
    groups = {"warm": [], "test": []}
    seen = {"warm": set(), "test": set()}
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines()):
        sample = json.loads(line)
        split = sample["split"]
        if split not in groups:
            raise ValueError(f"Unexpected split {split!r} at line {i+1}")
        file = path.parent / sample["path"]
        image = file.read_bytes()
        digest = hashlib.sha256(image).hexdigest()
        if digest != sample.get("sha256", digest).lower():
            raise ValueError(f"Image hash mismatch at {file}")
        seen[split].add(digest)
        mime = mimetypes.guess_type(file.name)[0]
        if not mime or not mime.startswith("image/"):
            raise ValueError(f"Unknown image type at {file}")
        meta = dict(id=sample["id"], split=split, manifest_index=i, input_sha256=digest,
                    path=sample["path"], expected=sample.get("text"))
        groups[split].append((meta, payload(image, mime)))
    if not all(groups.values()) or seen["warm"] & seen["test"]:
        raise ValueError("Expected separate non-empty warm and test images")
    return groups["warm"], groups["test"]


def cpu_ms(process):
    times = process.cpu_times()
    return (times.user + times.system) * 1000


def recognize(port, body, row, local):
    try:
        status, result = request(port, body)
        row["status"] = status
        if status != 200:
            raise ValueError(str(result))
        choice = result["choices"][0]
        if local:
            row.update(text=choice["message"]["content"], finish_reason=choice["finish_reason"])
            return
        timings = result["timings"]
        usage = result["usage"]
        row.update(text=choice["message"]["content"], finish_reason=choice["finish_reason"],
                   truncated=choice["finish_reason"] == "length",
                   prompt_tokens=usage["prompt_tokens"], generated_tokens=usage["completion_tokens"],
                   prompt_ms=timings["prompt_ms"], generated_ms=timings["predicted_ms"],
                   cached_tokens=timings["cache_n"], fingerprint=result["system_fingerprint"])
        if timings["cache_n"] or usage["prompt_tokens_details"]["cached_tokens"]:
            raise ValueError("Unexpected prompt cache hit")
        if choice["finish_reason"] != "stop" or not isinstance(row["text"], str):
            raise ValueError(f"Incomplete generation ({choice['finish_reason']})")
    except (OSError, HTTPException, KeyError, TypeError, ValueError, IndexError) as error:
        row["error"] = f"{type(error).__name__}: {error}"


def measure(process, port, cases, output, local):
    rows = []
    with output.open("x", encoding="utf-8") as stream:
        ready = process.memory_info().rss
        cpu = cpu_ms(process)
        start = perf_counter()
        for i, (meta, body) in enumerate(cases):
            row = dict(meta, index=i, error=None, truncated=False)
            cpu_before = cpu_ms(process)
            begin = perf_counter()
            recognize(port, body, row, local)
            end = perf_counter()
            cpu_after = cpu_ms(process)
            mem = process.memory_info()
            row.update(ms=(end - begin) * 1000, start_ms=(begin - start) * 1000,
                       end_ms=(end - start) * 1000, cpu_ms=cpu_after - cpu_before,
                       rss=mem.rss, peak_rss=mem.peak_wset, private_bytes=mem.private)
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream, flush=True)
    # Measure the serial wall clock including failures and inter-request bookkeeping.
    # Peak working set is the OS process-lifetime high water mark, including startup.
    wall = rows[-1]["end_ms"]
    total_cpu = cpu_after - cpu
    latency = sorted(r["ms"] for r in rows if r["error"] is None)
    n = len(latency)
    summary = dict(count=len(rows), success=n, failed=len(rows) - n,
                   truncated=sum(r["truncated"] for r in rows),
                   first_ms=rows[0]["ms"], wall_ms=wall, cpu_ms=total_cpu,
                   cores=total_cpu / wall, throughput=n * 1000 / wall,
                   cpu_per_success_ms=total_cpu / n if n else None,
                   ready_rss=ready, end_rss=mem.rss, peak_rss=mem.peak_wset,
                   p50=statistics.median(latency) if n else None,
                   p95=latency[math.ceil(n * .95) - 1] if n else None,
                   p99=latency[math.ceil(n * .99) - 1] if n else None)
    for key in ("prompt_tokens", "generated_tokens", "prompt_ms", "generated_ms", "cached_tokens"):
        summary[key] = sum(r.get(key, 0) for r in rows)
    return summary


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    choices=parser.add_mutually_exclusive_group()
    choices.add_argument("--maomi",action="store_true")
    choices.add_argument("--reference",choices=["torch","ov"])
    choices.add_argument("--compact",action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if any((out / name).exists() for name in ("summary.json", "rows.jsonl", "warm.jsonl", "server.log")):
        raise FileExistsError("Use a fresh output directory")
    warm, test = read_manifest(args.manifest)
    ref = None
    if args.reference:
        path = Path("G:/ocr-six/jit/rec.pt" if args.reference=="torch" else "../maomi_llm/artifacts/model-research/ocr/rec-static.onnx").resolve()
        ref = (args.reference,path)
        args.maomi=True
    # Local trial filenames are generic. Identify both halves by their exact
    # hashes in ocr-small/hf/PaddleOCR-VL-1.8/manifest.json before naming the model.
    weights = {path.name: sha256(path) for path in (() if args.maomi else (LANGUAGE, VISION))}
    if not args.maomi and weights != {
        "lang.gguf": "695d01acd352c3158440163488d1481b50104217d654d5b2f2f424da76b5a64e",
        "mmproj-Q8_0.gguf": "6cefbfb0e6df8ec145da74fec066036cac1ee8dc86192025a035e6b9227fe1da",
    }:
        raise ValueError("Unexpected PaddleOCR-VL-1.8 trial weights")
    if args.maomi:
        weights = {"v4.gguf": sha256(Path("artifacts/ocr-cpu/models/v4.gguf"))}
    if ref:
        weights = {ref[1].name: sha256(ref[1])}
    with server(out,args.maomi,ref,args.compact) as (process, port, command, load_ms):
        warm_stats = measure(process, port, warm, out / "warm.jsonl",args.maomi)
        summary = measure(process, port, test, out / "rows.jsonl",args.maomi)
        if process.cpu_affinity() != CORES:
            raise RuntimeError("Server affinity changed")
    summary.update(engine="llama.cpp", model="PaddleOCR-VL-1.8 Q4_K_M + Q8_0",
                   weights_sha256=weights, manifest_sha256=sha256(args.manifest),
                   mode="cross-model HTTP image to text", split="test", command=command,
                   cpus=CORES, workers=1, threads=4, batch=1, platform=platform.platform(),
                   prompt="OCR:", temperature=0, max_tokens=MAX_TOKENS, cache_prompt=False,
                   load_ms=load_ms, first_test_ms=summary["first_ms"],
                   first_ms=warm_stats["first_ms"], warm=warm_stats)
    if args.maomi:
        summary.update(engine=args.reference or "Maomi",model="PP-OCRv4 FP32",prompt=None,temperature=None,max_tokens=None,threads=1)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))
    if summary["failed"] or warm_stats["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
