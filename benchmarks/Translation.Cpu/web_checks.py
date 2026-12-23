"""Integration checks against the locally built Kestrel application and real weights."""
import concurrent.futures
import json
import os
from pathlib import Path
import time

import http_bench as bench
from run import HERE, LAB

bench.ROOT = LAB / ("http-validation-" + str(os.getpid()))
ids = [bench.QY, "small100", bench.PLAMO, "hy-mt3-1.8b", "index-translate-2b"]
bench.prepare(ids)
version = os.environ.get("MT_WEB", "web-pair")
mask = int(os.environ.get("MT_CHECK_MASK", "786432"))
server = bench.Server(version, mask, 180000, 16, 3)
out = HERE / "validation"
out.mkdir(exist_ok=True)
results = {}
try:
    server.wait(ids)
    for name in ids:
        bad = dict(model=name, input="Hello.", source="en", target="unknown")
        invalid = server.request("/v1/translations", bad)[0]
        data = bench.samples("business")
        selected = [data[i] for i in (0, 1, 3, 5)]
        # Get a single-request oracle before submitting competing work.
        serial = [server.translate((name, r)) for r in selected]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            tasks = [pool.submit(server.translate, (name, r)) for r in selected]
            cancelled = dict(model=name, input=data[15]["text"], source="en",
                             target="zh-hans" if name == bench.PLAMO else "zh")
            server.request("/v1/translations", cancelled, disconnect=True)
            rows = [task.result() for task in tasks]
        matches = all(a["status"] == b["status"] == 200 and a["text"] == b["text"] and a["id"] == b["id"]
                      for a, b in zip(serial, rows, strict=True))
        results[name] = dict(invalidLanguage=invalid, serial=serial, concurrent=rows, matches=matches)
        print(name, invalid, matches, [x["batch"] for x in rows], flush=True)
        (out / f"{version}-checks.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    assert all(x["invalidLanguage"] == 400 and x["matches"] for x in results.values())
finally:
    server.process.terminate()
    server.process.wait(timeout=20)
