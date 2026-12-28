"""Replay SMALL-100 against each locally built ASP.NET process on Windows."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import sys
import time

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Translation.Cpu"))
import http_bench as http


def lifecycle(server, name, first):
    row = http.samples("warmup")[0]
    server.request("/v1/translations", dict(model=name, input=row["text"], source="en", target="zh"),
                   disconnect=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        jobs = [pool.submit(server.translate, (name, sample)) for sample in http.samples("dev")[:16]]
        time.sleep(.05)
        if server.request(f"/admin/models/{name}/disable", post=True)[0] != 202:
            raise RuntimeError("Disable failed")
        statuses = [job.result()["status"] for job in jobs]
    if set(statuses) - {200, 409} or 409 not in statuses:
        raise RuntimeError(statuses)
    until = time.perf_counter() + 30
    while server.request(f"/admin/models/{name}/enable", post=True)[0] != 202:
        if time.perf_counter() >= until:
            raise TimeoutError("Enable failed")
        time.sleep(.1)
    server.wait([name])
    recovery = server.translate((name, row))
    if recovery["status"] != 200 or recovery["text"] != first["text"]:
        raise RuntimeError(recovery)
    print("Lifecycle OK", statuses, flush=True)


def measure(version, turn, clients, count):
    name = next(name for name, path in http.WEIGHTS.items() if name == path.parent.name and name.startswith("small"))
    http.prepare([name])
    start = time.perf_counter()
    server = http.Server(version + "-web", 85, 30000, 32, 1)
    try:
        server.wait([name])
        ready = (time.perf_counter() - start) * 1000
        warm = http.samples("warmup")[:4]
        first = server.translate((name, warm[0]))
        if first["status"] != 200 or server.measure([(name, r) for r in warm[1:]], 1)["success"] != len(warm)-1:
            raise RuntimeError(first)
        print(version, "ready, first ms", round(ready), round(first["ms"]), flush=True)
        if count == 0:
            lifecycle(server, name, first)
            return
        rows = http.samples("dev")
        random.Random(20261223 + turn).shuffle(rows)
        for c in clients:
            result = server.measure([(name, row) for row in rows[:count]], c)
            result.update(readyMs=ready, first=first, rss=server.stats.memory_info().rss)
            path = http.LAB / f"http-{version}-{turn}-c{c}.json"
            path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
            print(path.name, result["success"], result["rate"], result["peak"] >> 20, flush=True)
            if result["success"] != count:
                raise RuntimeError("Incomplete HTTP run")
    finally:
        server.process.terminate()
        server.process.wait(timeout=20)


if __name__ == "__main__":
    psutil.Process().cpu_affinity([0, 2, 4, 6])
    os.environ["DOTNET_PROCESSOR_COUNT"] = "4"
    http.LAB = Path(sys.argv[1]).resolve()
    http.ROOT = http.LAB / "data"
    cycle = int(sys.argv[3])
    clients = [int(value) for value in sys.argv[5:]] or ([1, 8] if cycle % 2 == 0 else [8, 1])
    measure(sys.argv[2], cycle, clients, int(sys.argv[4]))
