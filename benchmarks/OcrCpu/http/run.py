"""Loopback OCR test driver. Python 3.12, aiohttp, psutil. No retries in timed work."""
import argparse
import asyncio
import base64
import collections
import hashlib
import json
import math
import os
import platform
import random
import secrets
import shutil
import socket
import statistics
import time
from pathlib import Path

import aiohttp
import psutil

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "artifacts/ocr-cpu"
HTTP = ART / "http"
OLD = ROOT.parent / "maomi_llm/artifacts"
DET = "pp-ocrv6-tiny-det-onnx"
REC = "pp-ocrv6-tiny-rec-gguf-f32"


SCHEDULE = {
    "bucket_width": "bucketWidth", "chunk_lines": "chunkLines", "large_lines": "largeLines",
    "large_workers": "largeWorkers", "pixel_limit": "pixelLimit"
}


def schedule_options(p):
    p.add_argument("--bucket-width", type=int, help="Group by effective 48px-high line width, longest first")
    p.add_argument("--chunk-lines", type=int, help="Run up to N lines per lease, within a single bucket")
    p.add_argument("--large-lines", type=int, help="Apply a per-page worker cap at N boxes")
    p.add_argument("--large-workers", type=int, help="Workers per large page (default half CPU budget)")
    p.add_argument("--pixel-limit", type=int, help="Total pixels reserved before decode across active pages")


def schedule(a):
    return {key: getattr(a, key) for key in SCHEDULE if getattr(a, key) is not None}


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--dll", type=Path, help="OcrHttp.dll or Maomi.LLM.Web.dll")
    p.add_argument("--binary", action="store_true", help="Send original encoded image bytes with the model query parameter")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--det", type=Path, default=OLD / "web-data/models" / DET / "inference.onnx")
    p.add_argument("--v4", type=Path, default=OLD / "image-benchmark/ocr-point-swish-20261221-2152/models/rec-f32.gguf")
    p.add_argument("--v6", type=Path, default=next((OLD / "ocr-catalog/stage/models" / REC).glob("*.gguf"), None))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--split", choices=["test", "tune"], default="test")
    p.add_argument("--limit", type=int, default=0, help="Only for smoke tests")
    p.add_argument("--warm", type=int, default=3)
    p.add_argument("--clients", type=int, default=8)
    p.add_argument("--mode", choices=["v4", "v6", "mix", "detect", "line"], default="v4")
    p.add_argument("--cpus", default="2,4,6,8", help="Logical CPU list or all")
    p.add_argument("--threads", type=int, choices=[1, 2, 3, 4], default=1, help="Detector internal threads")
    p.add_argument("--pages", type=int, help="Maximum active pages. Defaults to CPU count")
    p.add_argument("--queue", type=int, default=32)
    p.add_argument("--wait-ms", type=int, default=60000)
    p.add_argument("--overload", action="store_true", help="1 active page, 1 queued, 12ms queue timeout")
    p.add_argument("--strict", action="store_true", help="Keep original recognition accumulation")
    p.add_argument("--sequential", action="store_true", help="One line at a time per page")
    p.add_argument("--cycles", type=int, default=1, help="Repeat workload on one process for sustained tests")
    p.add_argument("--timeout", type=float, default=180, help="HTTP timeout in seconds")
    schedule_options(p)
    a = p.parse_args()
    if any(x <= 0 for x in schedule(a).values()):
        p.error("All supplied schedule settings must be positive")
    if a.large_workers and not a.large_lines:
        p.error("--large-workers requires --large-lines")
    if a.sequential and (a.large_workers or a.large_lines):
        p.error("--sequential already limits each page to one worker")
    if a.binary and a.mode not in ("v4", "v6", "detect"):
        p.error("--binary supports v4, v6 and detect")
    a.web = a.mode in ("detect", "line")
    a.manifest = a.manifest or ART / ("data/lines.jsonl" if a.mode == "line" else "data/pages.jsonl")
    a.dll = a.dll or (HTTP / "frozen/src/Maomi.LLM.Web/bin/Release/net11.0/Maomi.LLM.Web.dll" if a.web
                      else HTTP / "baseline/OcrHttp.dll")
    if min(a.clients, a.warm, a.cycles, a.timeout) <= 0:
        p.error("clients, warm, cycles, timeout must be positive")
    if a.web and (a.overload or a.strict or a.sequential or a.pages or schedule(a)):
        p.error("This setting is for the page host only")
    if a.overload:
        a.pages, a.queue, a.wait_ms = 1, 1, 12
    if a.mode in ("mix", "v6", "line") and not a.v6:
        p.error("--v6 required")
    return a


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, default=str, indent=1), encoding="utf-8")


def inputs(a):
    manifest = [json.loads(s) for s in a.manifest.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    warm = [x for x in manifest if x["split"] == "warm" and (a.mode != "line" or x["width"] * 48 <= x["height"] * 320)][:a.warm]
    rows = [x for x in manifest if x["split"] == a.split]
    random.Random(20261222 + a.round).shuffle(rows)
    rows = rows[:a.limit or None]
    if not warm or not rows or len({r["id"] for r in rows + warm}) != len(rows + warm):
        raise ValueError("Missing warm/test items or duplicate ID")
    if {x["sha256"] for x in warm} & {x["sha256"] for x in rows}:
        raise ValueError("Warm/test digest overlap")

    def payload(i, row):
        data = (a.manifest.parent / row["path"]).read_bytes()
        if sha(data) != row["sha256"].lower():
            raise ValueError(row["id"])
        model = (["v4", "v6"][i % 2] if a.mode == "mix" else
                 DET if a.mode == "detect" else REC if a.mode == "line" else a.mode)
        body = data if a.binary else json.dumps({"model": model, "image": base64.b64encode(data).decode("ascii")}).encode()
        info = {k: row[k] for k in ("id", "width", "height", "sha256", "group") if k in row}
        return dict(info, model=model, uploadBytes=len(body)), body

    return [[payload(i, r) for i, r in enumerate(seq)] for seq in (warm, rows)]


def prepare_server(a, cpus):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT=str(a.threads),
               Logging__LogLevel__Default="Warning")
    args = ["dotnet", str(a.dll.resolve())]
    if a.web:
        root = a.out.resolve() / "web-data"
        env.update(MAOMI_OCR_QUEUE=str(a.queue), MAOMI_OCR_QUEUE_MS=str(a.wait_ms),
                   MAOMI_DATA=str(root), MAOMI_ADMIN_KEY=secrets.token_hex(20), ASPNETCORE_URLS=url)
        key, file = (REC, a.v6) if a.mode == "line" else (DET, a.det)
        catalog = json.loads((ROOT / "src/Maomi.LLM.Models/catalog.json").read_text(encoding="utf-8-sig"))
        entry = next(it for it in catalog if it["id"] == key)
        model = root / "models" / key / entry["entry"]
        model.parent.mkdir(parents=True)
        if sha(file.read_bytes()) != entry["files"][0]["sha256"]:
            raise ValueError("Web model digest mismatch")
        shutil.copyfile(file, model)
        (root / "enabled").mkdir()
        (root / "enabled" / key).write_text(entry["revision"])
        hashes = {key: sha(file.read_bytes())}
    else:
        args.extend(["--port", str(port), "--cores", str(len(cpus)), "--pages", str(a.pages or len(cpus)),
                     "--queue", str(a.queue), "--waitMs", str(a.wait_ms), "--fp32", str(not a.strict),
                     "--fair", str(not a.sequential), "--det", str(a.det.resolve()), "--v4", str(a.v4.resolve())])
        for key, value in schedule(a).items():
            args.extend(["--" + SCHEDULE[key], str(value)])
        hashes = {"v4": sha(a.v4.read_bytes()), DET: sha(a.det.read_bytes())}
        if a.mode in ("v6", "mix"):
            args.extend(["--v6", str(a.v6.resolve())])
            hashes[REC] = sha(a.v6.read_bytes())
    assemblies = {p.name: sha(p.read_bytes()) for p in a.dll.parent.glob("*.dll")
                  if p.name.startswith(("Maomi.LLM.", "OcrHttp"))}
    return url, args, env, hashes, assemblies


async def status(client, web):
    async with client.get("/v1/models" if web else "/stats") as r:
        r.raise_for_status()
        return await r.json()


async def request(client, route, row, seq, started):
    info, data = row
    begin = time.perf_counter()
    result = dict(info, seq=seq, offsetMs=(begin - started) * 1000, status="error")
    try:
        raw = route.endswith("/raw")
        async with client.post(route, data=data, params={"model":info["model"]} if raw else None,
                               headers={"Content-Type": "application/octet-stream" if raw else "application/json"}) as response:
            body = await response.read()
            result.update(ms=1000 * (time.perf_counter() - begin), status=response.status, bytes=len(body))
            if "X-Maomi-Queue-Ms" in response.headers:
                result["queueMs"] = float(response.headers["X-Maomi-Queue-Ms"])
            if response.status == 200:
                obj = json.loads(body)
                if route.endswith(("/document","/document/raw")):
                    if obj["model"] != info["model"]:
                        raise ValueError("Response model mismatch")
                    result.update({k: obj[k] for k in ("queueMs", "decodeMs", "detectMs", "recognitionMs", "wide")})
                    for key in ("pixelWaitMs", "headerMs", "chunks", "moved", "peakWorkers", "workerLimit"):
                        if key in obj:
                            result[key] = obj[key]
                    obj = obj["lines"]
                result.update(output=obj, boxes=len(obj) if isinstance(obj, list) else 1)
            else:
                result.update(error=body[:256].decode(errors="replace"))
    except asyncio.TimeoutError:
        result.update(ms=1000 * (time.perf_counter() - begin), status="timeout")
    except Exception as e:
        result.update(ms=1000 * (time.perf_counter() - begin), status="error", error=repr(e))
    return result


async def run_load(client, route, rows, a, process):
    memory = []

    async def monitor():
        while True:
            memory.append([time.perf_counter() - start, process.memory_info().rss, process.num_threads()])
            await asyncio.sleep(.1)

    async def worker():
        for i, row in items:
            results[i] = await request(client, route, row, i, start)

    def cpu_seconds():
        t = process.cpu_times()
        return t.user + t.system

    items = enumerate(rows * a.cycles)
    results = [None] * (len(rows) * a.cycles)
    before = await status(client, a.web)
    cpu0 = cpu_seconds()
    start = time.perf_counter()
    sampler = asyncio.create_task(monitor())
    try:
        await asyncio.gather(*(worker() for _ in range(a.clients)))
        wall = time.perf_counter() - start
        cpu = cpu_seconds() - cpu0
    finally:
        sampler.cancel()
        await asyncio.gather(sampler, return_exceptions=True)
    memory.append([wall, process.memory_info().rss, process.num_threads()])
    after = await status(client, a.web)
    dump(a.out / "memory.json", memory)
    with (a.out / "requests.jsonl").open("w", encoding="utf-8") as f:
        for item in results:
            print(json.dumps(item, ensure_ascii=False), file=f)
    ok = [r for r in results if r["status"] == 200]
    n = len(ok)
    total_lines = sum(r["boxes"] for r in ok)
    summary = dict(total=len(results), success=n, count=dict(collections.Counter(str(r["status"]) for r in results)),
                   wallSec=wall, cpuSec=cpu, meanCores=cpu / wall, cpuMs=cpu * 1000 / n if n else None,
                   throughput=n / wall, lines=total_lines, linesPerSec=total_lines / wall,
                   wide=sum(r.get("wide", 0) for r in ok), rss=max(r[1] for r in memory), rssEnd=memory[-1][1],
                   before=before, after=after)
    if not a.web:
        summary.update(allocated=after["allocated"] - before["allocated"])
    if schedule(a):
        if a.pixel_limit:
            stats = after["reservedPixels"]
            assert stats["current"] == 0 and stats["peak"] <= a.pixel_limit
        for r in ok:
            assert r["chunks"] <= r["boxes"] and r["moved"] <= r["boxes"]
            assert (r["peakWorkers"] or 0) <= r["workerLimit"]
    for key in ("ms", "queueMs", "decodeMs", "detectMs", "recognitionMs", "pixelWaitMs", "headerMs"):
        times = sorted(r[key] for r in ok if key in r)
        if times:
            summary[key] = [statistics.median(times), times[math.ceil(.95 * n) - 1], times[math.ceil(.99 * n) - 1]]
    return summary


async def check_recovery(client, route, warm, before):
    # Disconnect a client after the request is admitted. Do not time the probe.
    task = asyncio.create_task(request(client, route, warm, 0, time.perf_counter()))
    for _ in range(200):
        if (await status(client, False))["active"] or task.done():
            break
        await asyncio.sleep(.001)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    for _ in range(500):
        now = await status(client, False)
        if not now["active"] and not now["queued"] and now["cancelled"] > before["cancelled"]:
            break
        await asyncio.sleep(.01)
    recovered = await request(client, route, warm, 0, time.perf_counter())
    return {"cancel": now, "recovered": recovered}


async def main(a):
    warm, rows = inputs(a)
    a.out.mkdir(parents=True, exist_ok=False)
    caller = psutil.Process()
    available = caller.cpu_affinity()
    cpus = available if a.cpus == "all" else list(map(int, a.cpus.split(",")))
    if not set(cpus) <= set(available) or a.threads > len(set(cpus)) or len(cpus) != len(set(cpus)):
        raise ValueError("Invalid CPU budget")
    url, args, env, hashes, assemblies = prepare_server(a, cpus)
    # Avoid placing the client on SMT siblings of the first six P-cores on this i5.
    other = [x for x in available if x not in cpus and (x >= 12 or x ^ 1 not in cpus)]
    if other:
        caller.cpu_affinity(other)
    meta = dict(args=vars(a), os=platform.platform(), python=platform.python_version(), cpus=cpus,
                caller=caller.cpu_affinity(), weights=hashes, assemblies=assemblies, tieredCompilation=False, readyToRun=os.environ.get("DOTNET_ReadyToRun","default"),
                manifest=sha(a.manifest.read_bytes()), seed=20261222 + a.round)
    dump(a.out / "config.json", meta)
    route = "/v1/ocr/" + (a.mode if a.web else "document")
    if a.binary: route += "/raw"
    startup = time.perf_counter()
    with (a.out / "server.log").open("wb") as log:
        caller.cpu_affinity(cpus)
        p = psutil.Popen(args, env=env, stdout=log, stderr=log)
        caller.cpu_affinity(other or available)
        try:
            p.cpu_affinity(cpus)
            headers = {"Authorization": "Bearer " + env["MAOMI_ADMIN_KEY"]} if a.web else {}
            async with aiohttp.ClientSession(base_url=url, headers=headers, timeout=aiohttp.ClientTimeout(total=a.timeout),
                                             connector=aiohttp.TCPConnector(limit=a.clients + 2)) as client:
                while True:
                    if p.poll() is not None or time.perf_counter() - startup > 90:
                        raise RuntimeError("Server unavailable, check server.log")
                    try:
                        ready_state = await status(client, a.web)
                        if ready_state:
                            if any(ready_state.get(SCHEDULE[k]) != v for k, v in schedule(a).items()):
                                raise RuntimeError("Schedule option ignored. Rebuild OcrHttp.dll and pass --dll")
                            break
                    except aiohttp.ClientConnectionError:
                        pass
                    await asyncio.sleep(.05)
                ready = time.perf_counter() - startup
                probe = [await request(client, route, r, i, time.perf_counter()) for i, r in enumerate(warm)]
                dump(a.out / "warm.json", probe)
                if any(x["status"] != 200 for x in probe):
                    raise ValueError("Warm-up failed, inspect warm.json")
                stats = await run_load(client, route, rows, a, p)
                stats.update(readySec=ready, firstMs=probe[0]["ms"])
                dump(a.out / "summary.json", stats)
                print(a.out.name, {k: v for k, v in stats.items() if k not in ("before", "after")}, flush=True)
                if a.overload:
                    check = await check_recovery(client, route, warm[0], stats["after"])
                    dump(a.out / "recovery.json", check)
                    assert check["recovered"]["status"] == 200 and check["recovered"]["output"] == probe[0]["output"]
                    assert check["cancel"]["cancelled"] and check["cancel"]["rejected"] and check["cancel"]["timedOut"]
                if a.web:
                    async with client.post("/admin/models/" + (DET if a.mode == "detect" else REC) + "/disable") as r:
                        assert r.status == 202
                    for _ in range(250):
                        async with client.get("/admin/models") as r:
                            state = next(m for m in await r.json() if m["id"] == (DET if a.mode == "detect" else REC))
                        if state["state"] == "local":
                            break
                        await asyncio.sleep(.02)
                    dump(a.out / "disabled.json", state)
                    assert state["state"] == "local"
                else:
                    async with client.post("/stop") as r:
                        await r.read()
                    assert p.wait(timeout=30) == 0
                    expected = ("Released: engine=" + os.environ["OCR_ENGINE"] + ", pixels=0, permits=0"
                                if a.dll.name == "OcrHttpReference.dll" else
                                "Released: sessions=0, reserved=0, pixels=0, permits=0")
                    assert expected in (a.out / "server.log").read_text()
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=15)
            caller.cpu_affinity(available)


if __name__ == "__main__":
    asyncio.run(main(arguments()))
