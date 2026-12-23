"""Mixed directions, sustained arrivals, burst and recovery on one warm server."""
import concurrent.futures
import json
import os
import random
import statistics
import time
from collections import Counter

import http_bench as http
from run import HERE, LAB, exclusive

VERSION = os.environ.get("MT_WEB", "web-pair")


def measure(server, name, pairs, hz, clients=64, cycle=0):
    def cpu_time():
        times = server.stats.cpu_times()
        return (times.user + times.system) * 1000

    def send(index, pair):
        offset = http.clock() - start
        row = server.translate(pair)
        row.update(sentMs=1000 * offset, scheduleLagMs=1000 * (offset - index / hz),
                   sourceId=row["id"], id=f"{index:04d}." + row["id"], group=pair[1]["group"])
        return row

    memory = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
        before = cpu_time()
        start = http.clock()
        tasks = []
        for index, pair in enumerate(pairs):
            time.sleep(max(0, start + index / hz - http.clock()))
            tasks.append(pool.submit(send, index, pair))
            if index % hz == 0:
                memory.append(dict(second=index // hz, workingSet=server.stats.memory_info().rss,
                                   pending=sum(not task.done() for task in tasks)))
        rows = [task.result() for task in tasks]
        seconds = http.clock() - start
        cpu_ms = cpu_time() - before
    complete = [r for r in rows if r["status"] == 200 and (r["text"] or "").strip()]
    latency = sorted(r["ms"] for r in complete)
    report = dict(hz=hz, clients=clients, results=rows, success=len(complete), seconds=seconds,
                  rate=len(complete) / seconds, cpuMs=cpu_ms, memory=memory,
                  peak=server.stats.memory_info().peak_wset, rss=server.stats.memory_info().rss)
    output = HERE / f"http/{name}.{VERSION}.c{clients}.r{cycle}.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False), encoding="utf8")
    temporary.replace(output)
    print(name, Counter(r["status"] for r in rows), report["rate"],
          statistics.quantiles(latency, n=20, method="inclusive")[-1] if len(latency) > 1 else None, flush=True)
    return rows


def sustained():
    http.ROOT = LAB / ("http-traffic-" + str(os.getpid()))
    http.prepare([http.QY])
    inputs = http.samples("dev") + http.samples("dev", "zh-en")
    seen = {}
    with exclusive():
        server = http.Server(VERSION, 85, 30000, 32, 3)
        try:
            server.wait([http.QY])
            for pair in ("en-zh", "zh-en"):
                for row in http.samples("warmup", pair):
                    assert server.translate((http.QY, row))["status"] == 200
            for name, cycles, hz in (("sustained", 5, 16), ("shock", 1, 80), ("recovery", 1, 16)):
                jobs = []
                for cycle in range(cycles):
                    items = list(inputs)
                    random.Random(20261223 + cycle + len(seen)).shuffle(items)
                    jobs.extend((http.QY, r) for r in items)
                results = measure(server, name, jobs, hz)
                for row in results:
                    if row["status"] != 200:
                        continue
                    assert row["text"] == seen.setdefault(row["sourceId"], row["text"]), row
        finally:
            server.process.terminate()
            server.process.wait(20)


if __name__ == "__main__":
    sustained()
