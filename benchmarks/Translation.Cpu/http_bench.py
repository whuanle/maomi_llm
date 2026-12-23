"""Local HTTP exercise. Keep the same assets and admission order across variants."""
import argparse
import concurrent.futures
import http.client
import json
import os
import random
import secrets
import shutil
import socket
import statistics
import subprocess
import time
from pathlib import Path

import psutil

from run import HERE, LAB, MODELS, WEIGHTS, exclusive

QY = "qingyi-mt-140m"
PLAMO = "plamo-3-translate-0.8b"
DATA = HERE / "reference/data"
ROOT = LAB / os.environ.get("MT_HTTP_ROOT", "http-data")
clock = time.perf_counter


def prepare(ids):
    catalog = json.loads((HERE.parents[1] / "src/Maomi.LLM.Models/catalog.json").read_bytes())
    (ROOT / "enabled").mkdir(parents=True, exist_ok=True)
    for model in catalog:
        if model["group"] != "Translation" or model["kind"] != "Ready":
            continue
        name = model["id"]
        marker = ROOT / "enabled" / name
        if name not in ids:
            marker.unlink(missing_ok=True)
            continue
        source = WEIGHTS["qingyi"].parent if name == QY else MODELS / name
        for file in model["files"]:
            src = source / file["path"]
            dst = ROOT / "models" / name / file["path"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                if src.drive == dst.drive:
                    os.link(src, dst)
                else:
                    shutil.copyfile(src, dst)
        marker.write_text(model["revision"])


def samples(name, direction="en-zh"):
    return [json.loads(line) for line in (DATA / f"{name}.{direction}.jsonl").read_text(encoding="utf8").split("\n") if line]


class Server:
    def __init__(self, version, mask, timeout, queue, batch):
        self.key = secrets.token_hex()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        env = dict(os.environ, MAOMI_DATA=str(ROOT), MAOMI_ADMIN_KEY=self.key,
                   MAOMI_TRANSLATION_QUEUE_MS=str(timeout), MAOMI_TRANSLATION_QUEUE=str(queue),
                   MAOMI_TRANSLATION_BATCH=str(batch), DOTNET_TieredCompilation="0",
                   ASPNETCORE_URLS=f"http://127.0.0.1:{self.port}", Logging__LogLevel__Default="Warning")
        dll = LAB / version / "bin/Maomi.LLM.Web/release/Maomi.LLM.Web.dll"
        self.process = subprocess.Popen(["dotnet", dll], env=env)
        self.stats = psutil.Process(self.process.pid)
        self.stats.cpu_affinity([i for i in range(64) if mask & (1 << i)])

    def request(self, route, payload=None, post=False, disconnect=False):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=180)
        try:
            headers = {"Authorization": "Bearer " + self.key, "Content-Type": "application/json"}
            connection.request("POST" if post or payload else "GET", route,
                               json.dumps(payload).encode() if payload else None, headers)
            if disconnect:
                return
            response = connection.getresponse()
            raw = response.read()
            return response.status, dict(response.getheaders()), json.loads(raw) if raw else {}
        finally:
            connection.close()

    def wait(self, ids):
        until = clock() + 180
        while clock() < until and self.process.poll() is None:
            try:
                models = self.request("/admin/models")[2]
                state = {m["id"]: m["state"] for m in models if m["id"] in ids}
                if "failed" in state.values():
                    raise RuntimeError([m for m in models if m["id"] in ids])
                if len(state) == len(ids) and set(state.values()) == {"active"}:
                    return
            except ConnectionRefusedError:
                pass
            time.sleep(.15)
        raise RuntimeError("Timed out waiting for the local service")

    def translate(self, pair):
        name, row = pair
        data = dict(model=name, input=row["text"], source=row["source"], target=row["target"])
        if name == PLAMO:
            for key in ("source", "target"):
                if data[key] == "zh":
                    data[key] = "zh-hans"
        start = clock()
        code, headers, body = self.request("/v1/translations", data)
        elapsed = (clock()-start)*1000
        return dict(model=name, id=row["id"], status=code, ms=elapsed, text=body.get("text"),
                    queueMs=float(headers["X-Maomi-Queue-Ms"]) if "X-Maomi-Queue-Ms" in headers else None,
                    batch=int(headers.get("X-Maomi-Batch-Size", 0)))

    def measure(self, pairs, clients, hz=0):
        def cpu():
            c = self.stats.cpu_times()
            return c.user + c.system
        with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
            before = cpu()
            start = clock()
            pending = []
            for i, pair in enumerate(pairs):
                if hz:
                    time.sleep(max(0, start + i/hz-clock()))
                pending.append(pool.submit(self.translate, pair))
            rows = [job.result() for job in pending]
            elapsed = clock() - start
            used = cpu() - before
        ok = [r for r in rows if r["status"] == 200 and r["text"]]
        return dict(clients=clients, hz=hz, seconds=elapsed, cpuMs=used*1000,
                    peak=self.stats.memory_info().peak_wset, success=len(ok), rate=len(ok)/elapsed, results=rows)


def run(args):
    ids = args.models
    prepare(ids)
    server = Server(args.version, args.mask, args.timeout, args.queue, args.batch)
    out = HERE / "http"
    out.mkdir(exist_ok=True)
    try:
        server.wait(ids)
        for name in ids:
            warm = server.translate((name, samples("warmup")[0]))
            if warm["status"] != 200:
                raise RuntimeError(warm)
        for round_index in range(args.rounds):
            test = samples(args.split)
            random.Random(20261223 + round_index).shuffle(test)
            if args.count:
                test = test[:args.count]
            pairs = [(ids[i % len(ids)], row) for i, row in enumerate(test)]
            for c in args.clients:
                result = server.measure(pairs, c, args.hz)
                result.update(version=args.version, mask=args.mask, queue=args.queue, timeout=args.timeout,
                              maxBatch=args.batch, cycle=round_index)
                path = out / f"{args.label}.{args.version}.c{c}.r{round_index}.json"
                path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
                print(path.name, result["success"], result["rate"], flush=True)
        if args.lifecycle:
            name = ids[0]
            data = dict(model=name, input=samples("dev")[5]["text"], source="en", target="zh")
            server.request("/v1/translations", data, disconnect=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
                jobs = [pool.submit(server.translate, (name, row)) for row in samples("dev")[:12]]
                time.sleep(.04)
                disable = server.request(f"/admin/models/{name}/disable", post=True)[0]
                rows = [job.result() for job in jobs]
            until = clock() + 30
            while clock() < until:
                if server.request(f"/admin/models/{name}/enable", post=True)[0] == 202:
                    break
                time.sleep(.1)
            server.wait(ids)
            recovery = server.translate((name, samples("business")[0]))
            if disable != 202 or recovery["status"] != 200 or any(r["status"] >= 500 and r["status"] != 504 for r in rows):
                raise RuntimeError((disable, recovery, rows))
            (out / f"{args.label}.{args.version}.lifecycle.json").write_text(json.dumps(dict(disable=disable, pending=rows, recovery=recovery), ensure_ascii=False), encoding="utf8")
    finally:
        server.process.terminate()
        server.process.wait(timeout=20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("label")
    parser.add_argument("--models", nargs="+", default=[QY])
    parser.add_argument("--clients", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--mask", type=int, default=85)
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=30000)
    parser.add_argument("--queue", type=int, default=32)
    parser.add_argument("--count", type=int)
    parser.add_argument("--hz", type=float, default=0)
    parser.add_argument("--lifecycle", action="store_true")
    args = parser.parse_args()
    if args.mask == 85:
        with exclusive():
            run(args)
    else:
        run(args)
