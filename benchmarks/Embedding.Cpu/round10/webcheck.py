"""Local Release Web JevEmbed comparison. Use --verify [records.zip] for offline replay."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import secrets
import socket
from statistics import median
import struct
import subprocess
import sys
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round9"))
from compat import results, web

OUT = web.ROOT / "artifacts/r10-web"
HOST = "127.0.0.1"
CLIENTS = 8
ORDER = [(0, 0), (0, 1), (1, 1), (1, 0)]
LIMITS = dict(cpuLimit=4, workers=2, batchLimit=4, queueLimit=32,
              queueTimeoutMs=5000, byteLimit=6144 << 20)
CORES = [0, 2, 4, 6]


def references():
    with ZipFile(HERE.parent / "round9/records.zip") as z:
        rows = results.rows(z.read("compare/quality-vectors.csv"))
    expected = {}
    for r in (0, 1):
        for model in web.MODELS:
            column = "refSha256" if model == web.MODELS[0] else "sha256"
            refs = {x["key"]: (int(x["tokens"]), int(x["dim"]), x[column])
                    for x in rows if x["model"] == model and x["mode"] == "query"
                    and x["round"] == str(r) and x["version"] == "full" and x["reference"] == "base"}
            if len(refs) != 100 or sum(x[0] for x in refs.values()) != 1270:
                raise ValueError("Unexpected round 9 reference set")
            expected[r, model] = refs  # CSV order is the round-specific input order.
    return expected


def check_capacity(cap):
    if (any(cap[k] != v for k, v in LIMITS.items())
            or any(cap[k] for k in ("rejected", "expired", "running", "queued", "activeCompute"))
            or not 0 < cap["peakCompute"] <= 4
            or not 0 < cap["controlledBytes"] <= cap["peakControlledBytes"] <= cap["byteLimit"]):
        raise ValueError(("Web capacity", cap))


def check_phase(phase, model, refs, flag, previous, warm):
    cap, rows = phase["capacity"], phase["rows"]
    check_capacity(cap)
    n = CLIENTS if warm else 100
    if [x["key"] for x in rows] != list(refs)[:n] or cap["submittedVectors"] != previous["submittedVectors"] + n:
        raise ValueError("Unexpected query order or submitted count")
    batches = defaultdict(list)
    events = []
    for x in rows:
        if (x["model"] != model or x["truncated"] != 0 or x["status"] != 200
                or (x["tokens"], x["dim"], x["sha256"]) != refs[x["key"]]
                or not 0 <= x["startNs"] < x["endNs"]
                or not 0 <= x["queueMs"] < LIMITS["queueTimeoutMs"]):
            raise ValueError(("Invalid HTTP result", model, x["key"]))
        events.extend([(x["startNs"], 1), (x["endNs"], -1)])
        batches[x["batchId"]].append(x)
    active = peak = 0
    for _, delta in sorted(events):
        active += delta
        peak = max(active, peak)
    if peak != CLIENTS or set(batches) != set(range(previous["batches"] + 1, cap["batches"] + 1)):
        raise ValueError("Unexpected concurrency or batch counters")
    sizes = Counter(map(len, batches.values()))
    for group in batches.values():
        tokens = sum(x["tokens"] for x in group)
        if (len(group) > (4 if flag else 1)
                or any(x["batchSize"] != len(group) or x["batchTokens"] != tokens for x in group)):
            raise ValueError("Inconsistent batch headers")
    if warm:
        return
    if flag and len(batches) == n:
        raise ValueError("Batching enabled but no requests coalesced")
    seconds = (max(x["endNs"] for x in rows) - min(x["startNs"] for x in rows)) / 1e9
    latency = sorted((x["endNs"] - x["startNs"]) / 1e6 for x in rows)
    queue = sorted(x["queueMs"] for x in rows)
    return dict(seconds=round(seconds, 6), qps=round(n / seconds, 3),
                p50ms=round(latency[49], 3), p95ms=round(latency[94], 3), queueP95ms=queue[94],
                batches=len(batches), meanBatch=round(n / len(batches), 3),
                **{f"size{i}": sizes[i] for i in range(1, 5)},
                peakCompute=cap["peakCompute"], peakControlledBytes=cap["peakControlledBytes"])


def reports(runs, expected):
    rounds, summary = [], []
    for run, (r, flag) in zip(runs, ORDER, strict=True):
        if (run["round"], run["enabled"], run["packed"], run["cores"]) != (r, flag, 1, CORES):
            raise ValueError("Unexpected Web configuration or run order")
        prev = dict(batches=0, submittedVectors=0)
        for pair, model in zip(run["models"], web.MODELS, strict=True):
            for phase, warm in ((pair["warm"], True), (pair["measured"], False)):
                stats = check_phase(phase, model, expected[r, model], flag, prev, warm)
                prev = phase["capacity"]
            rounds.append(dict(model=model, round=r, enabled=flag, **stats))
    for model in web.MODELS:
        for flag in (0, 1):
            group = [x for x in rounds if x["model"] == model and x["enabled"] == flag]
            stats = {k: round(median(x[k] for x in group), 6)
                     for k in ("seconds", "qps", "p50ms", "p95ms", "queueP95ms", "batches", "meanBatch")}
            if not flag:
                base = stats
            summary.append(dict(model=model, enabled=flag, runs=len(group), **stats,
                                qpsPct=round(100 * (stats["qps"] / base["qps"] - 1), 2),
                                p95Pct=round(100 * (stats["p95ms"] / base["p95ms"] - 1), 2)))
    return {"rounds.csv": results.encode(rounds), "summary.csv": results.encode(summary)}


def serve(folder, r, flag, expected, texts):
    import psutil

    with socket.socket() as listener:
        listener.bind((HOST, 0))
        port = listener.getsockname()[1]
    url = f"http://{HOST}:{port}"
    secret = secrets.token_hex()
    # Ignore inherited service settings, endpoint overrides and proxy bypasses.
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(
        ("MAOMI_", "ASPNETCORE_", "KESTREL", "DOTNET_", "URLS", "HTTP_", "HTTPS_", "NO_PROXY", "ALL_PROXY"))}
    env.update(MAOMI_DATA=str(folder), MAOMI_ADMIN_KEY=secret, ASPNETCORE_URLS=url,
               HTTP_PROXY=f"http://{HOST}:1", HTTPS_PROXY=f"http://{HOST}:1",
               DOTNET_PROCESSOR_COUNT="4", DOTNET_TieredCompilation="0",
               Logging__LogLevel__Default="Warning", MAOMI_EMBEDDING_PACKED="1",
               MAOMI_EMBEDDING_CPU="4", MAOMI_EMBEDDING_WORKERS="2", MAOMI_EMBEDDING_BATCH="4",
               MAOMI_EMBEDDING_QUEUE="32", MAOMI_EMBEDDING_QUEUE_MS="5000",
               MAOMI_EMBEDDING_MEMORY_MIB="6144", MAOMI_EMBEDDING_JEVEMBED_BATCH=str(flag))

    def request(path, payload=None):
        conn = HTTPConnection(HOST, port, timeout=60)
        try:
            conn.request("GET" if payload is None else "POST", path, payload,
                         {"Authorization": "Bearer " + secret, "Content-Type": "application/json"})
            response = conn.getresponse()
            data = response.read()
            end = time.perf_counter_ns()
            if response.status != 200:
                raise RuntimeError((path, response.status))
            return end, response, json.loads(data)
        finally:
            conn.close()

    def capacity():
        deadline = time.monotonic() + 5
        while True:
            cap = request("/admin/embeddings/capacity")[2]
            if not any(cap[k] for k in ("activeCompute", "queued", "running")):
                return cap
            if time.monotonic() >= deadline:
                raise RuntimeError("Web did not drain")
            time.sleep(.01)

    def embed(key):
        start = time.perf_counter_ns()
        end, response, body = request("/v1/embeddings", payloads[key])
        vector = body["vector"]
        digest = sha256(struct.pack(f"<{len(vector)}f", *vector)).hexdigest()
        h = response.headers
        return dict(key=key, status=response.status, model=body["model"], sha256=digest, dim=len(vector),
                    tokens=int(h["X-Maomi-Tokens"]), truncated=int(h["X-Maomi-Truncated"]),
                    batchId=int(h["X-Maomi-Batch-Id"]), batchSize=int(h["X-Maomi-Batch-Size"]),
                    batchTokens=int(h["X-Maomi-Batch-Tokens"]), queueMs=float(h["X-Maomi-Queue-Ms"]),
                    startNs=start - origin, endNs=end - origin)

    proc = subprocess.Popen(["dotnet", web.WEB, "--urls", url], env=env)
    try:
        server = psutil.Process(proc.pid)
        server.cpu_affinity(CORES)
        if sorted(server.cpu_affinity()) != CORES:
            raise RuntimeError("Could not set Web affinity")
        deadline = time.monotonic() + 90
        while proc.poll() is None and time.monotonic() < deadline:
            try:
                states = {x["id"]: x["state"] for x in request("/admin/models")[2] if x["id"] in web.MODELS}
                if all(states.get(m) == "active" for m in web.MODELS):
                    break
                if "failed" in states.values():
                    raise RuntimeError(states)
            except ConnectionRefusedError:
                pass
            time.sleep(.1)
        else:
            raise RuntimeError("Web startup failed")

        pairs = []
        prev = dict(batches=0, submittedVectors=0)
        with ThreadPoolExecutor(CLIENTS) as pool:
            for model in web.MODELS:
                refs = expected[r, model]
                payloads = {k: json.dumps(dict(model=model, input=texts[k])) for k in refs}
                pair = {}
                for name in ("warm", "measured"):
                    warm = name == "warm"
                    origin = time.perf_counter_ns()
                    rows = list(pool.map(embed, list(refs)[:CLIENTS] if warm else refs))
                    phase = pair[name] = dict(capacity=capacity(), rows=rows)
                    stats = check_phase(phase, model, refs, flag, prev, warm)
                    prev = phase["capacity"]
                pairs.append(pair)
                print(model, "round", r, "enabled", flag, stats, flush=True)
        return dict(round=r, enabled=flag, packed=1, cores=CORES, models=pairs)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def measure(expected):
    texts = {k: v["text"] for k, v in json.loads((web.LAB / "query-en.json").read_bytes()).items()}
    if any(sha256(("1226:" + t).encode()).hexdigest() != k for k, t in texts.items()):
        raise ValueError("Changed query text")
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as name:
        folder = Path(name)
        web.prepare(folder)
        runs = [serve(folder, r, flag, expected, texts) for r, flag in ORDER]
    stats = reports(runs, expected)
    with ZipFile(OUT / "records.zip", "w", compression=ZIP_DEFLATED) as z:
        z.writestr("web.json", json.dumps(runs, allow_nan=False))
        for name, data in stats.items():
            z.writestr(name, data)
            (OUT / name).write_bytes(data)


def verify(path, expected):
    with ZipFile(path) as z:
        stats = reports(json.loads(z.read("web.json")), expected)
        for name, data in stats.items():
            if z.read(name) != data:
                raise ValueError("Inconsistent archived " + name)
    print(stats["summary.csv"].decode(), end="")
    print("PASS 800 measured and 64 warm Web responses against round 9 hashes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", nargs="?", type=Path, const=HERE / "web.zip")
    args = parser.parse_args()
    expected = references()
    if args.verify is None:
        measure(expected)
    verify(args.verify or OUT / "records.zip", expected)
