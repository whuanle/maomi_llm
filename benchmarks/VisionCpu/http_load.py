"""Launch a real Kestrel process per configuration and retain every HTTP outcome."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
import secrets
import socket
import subprocess
import threading
import time

import psutil


def parse_list(value):
    return list(map(int, value.split(",")))


def prepare(name, index):
    encoded = base64.b64encode((images / "val2017" / name).read_bytes()).decode("ascii")
    return name, json.dumps({"model": models[index % len(models)], "image": encoded}).encode()


def percentile(times, fraction):
    return sorted(times)[math.ceil(len(times) * fraction) - 1] if times else None


def measure(executable, slots, turn):
    folder = args.out / f"s{slots}-r{turn}"
    folder.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(24)
    env = dict(os.environ, MAOMI_ADMIN_KEY=key, MAOMI_DATA=str((folder / "data").resolve()),
               MAOMI_YOLO_MODEL_DIR=str(args.model.resolve()), DOTNET_TieredCompilation="0",
               DOTNET_PROCESSOR_COUNT=str(len(args.cpu)), Logging__LogLevel__Default="Warning")
    env.pop("MAOMI_YOLO_MODEL_CONCURRENCY", None)
    if slots:
        env["MAOMI_YOLO_MODEL_CONCURRENCY"] = str(slots)
    command = [str(executable.resolve()), "--urls", f"http://127.0.0.1:{port}"]
    if executable.suffix == ".dll":
        command.insert(0, "dotnet")
    names = (images / f"test{turn % 3}.txt").read_text().splitlines()[:args.count]
    payloads = [prepare(name, i) for i, name in enumerate(names)]
    warm = [prepare(name, i) for i, name in enumerate((images / "warm0.txt").read_text().splitlines())]
    client = psutil.Process()
    client.cpu_affinity(args.cpu)
    start = time.perf_counter()
    with (folder / "server.log").open("w") as log:
        server = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    client.cpu_affinity(args.client)
    process = psutil.Process(server.pid)
    local = threading.local()

    def request(item):
        name, data = item
        video = name.endswith(".mp4")
        path = "/v1/vision/video/detect?model=" + models[0] if video else "/v1/vision/detect"
        headers = {"Authorization": "Bearer " + key, "Content-Type": "video/mp4" if video else "application/json"}
        if not hasattr(local, "connection"):
            local.connection = HTTPConnection("127.0.0.1", port, timeout=120)
        conn = local.connection
        before = time.perf_counter()
        try:
            conn.request("POST", path, data, headers)
            response = conn.getresponse()
            raw = response.read()
            ms = (time.perf_counter() - before) * 1000
            return dict(name=name, ms=ms, status=response.status, size=len(raw), body=raw.decode())
        except OSError as error:
            conn.close()
            return dict(name=name, ms=(time.perf_counter() - before) * 1000,
                        status=0, size=0, body=type(error).__name__)

    def cpu_seconds():
        counter = process.cpu_times()
        return counter.user + counter.system

    try:
        process.cpu_affinity(args.cpu)
        while True:
            if time.perf_counter() - start > 60 or server.poll() is not None:
                raise RuntimeError(folder / "server.log")
            try:
                health = HTTPConnection("127.0.0.1", port, timeout=1)
                health.request("GET", "/health")
                if health.getresponse().read() == b"ok":
                    break
            except OSError:
                time.sleep(.05)
            finally:
                health.close()
        ready = (time.perf_counter() - start) * 1000
        initial = [request(item) for item in warm]
        if any(row["status"] != 200 for row in initial):
            raise ValueError(initial[0])
        (folder / "startup.json").write_text(json.dumps(dict(
            ready_ms=ready, affinity=process.cpu_affinity(), models=models, warm=initial)))
        for concurrency in args.concurrency:
            with ThreadPoolExecutor(concurrency + len(args.video)) as pool:
                before_cpu = cpu_seconds()
                before = time.perf_counter()
                videos = [pool.submit(request, (clip.name, clip.read_bytes())) for clip in args.video]
                if videos:
                    time.sleep(.05)
                rows = list(pool.map(request, payloads))
                elapsed = time.perf_counter() - before
                for index, video in enumerate(videos):
                    movie = video.result()
                    rows.append(movie)
                    events = [json.loads(line) for line in movie["body"].splitlines()]
                    suffix = f"-{index}" if len(videos) > 1 else ""
                    (folder / f"video-{concurrency}{suffix}.json").write_text(json.dumps(events))
                    if movie["status"] != 200 or not events or events[-1]["kind"] != "complete":
                        raise RuntimeError((movie["status"], events[-1:] or movie["body"][:100]))
                total = time.perf_counter() - before
                cpu = cpu_seconds() - before_cpu
                memory = process.memory_info()
            times = [r["ms"] for r in rows[:len(payloads)] if r["status"] == 200]
            result = dict(slots=slots, turn=turn, concurrency=concurrency, images=len(names),
                          success=len(times), status=dict(Counter(r["status"] for r in rows[:len(payloads)])),
                          seconds=elapsed, total_seconds=total, goodput=len(times) / elapsed,
                          cpu_seconds=cpu, rss=memory.rss, p50=percentile(times, .50),
                          p95=percentile(times, .95), p99=percentile(times, .99))
            prefix = folder / f"c{concurrency}"
            with prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            prefix.with_suffix(".json").write_text(json.dumps(result))
            print(result, flush=True)
        if request(warm[0])["status"] != 200:
            raise RuntimeError("No recovery after load")
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


parser = argparse.ArgumentParser()
parser.add_argument("base", type=Path)
parser.add_argument("current", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--model", type=Path, default=Path("artifacts/yolov8n"))
parser.add_argument("--cpu", type=parse_list, default="0,1,2,3")
parser.add_argument("--client", type=parse_list, default="4,5")
parser.add_argument("--slots", type=parse_list, default="0,1,2,4")
parser.add_argument("--concurrency", type=parse_list, default="1,2,4,8,16,32")
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--count", type=int, default=100)
parser.add_argument("--video", type=Path, nargs="+", default=[])
parser.add_argument("--models", help="Comma-separated model directory names below --model")
args = parser.parse_args()
models = args.models.split(",") if args.models else [args.model.name]
images = Path("artifacts/coco")
for turn in range(args.rounds):
    offset = turn % len(args.slots)
    for slots in args.slots[offset:] + args.slots[:offset]:
        measure(args.current if slots else args.base, slots, turn)
