"""Replay the first five-model HTTP trial on the final service and check each translation."""
import json
import os
import random
from collections import Counter

import http_bench as http
from run import HERE, LAB

version = os.environ.get("MT_WEB", "web-pair")
mask = int(os.environ.get("MT_CHECK_MASK", "786432"))
http.ROOT = LAB / ("http-mixed-" + str(os.getpid()))
previous = json.loads((HERE / "http/smallmix.web-opt.c8.r0.json").read_bytes())
business = {r["id"]: r for pair in ("en-zh", "zh-en") for r in http.samples("business", pair)}
pairs = [(r["model"], business[r["id"]]) for r in previous["results"]]
models = sorted(set(name for name, _ in pairs))
http.prepare(models)
server = http.Server(version, mask, 180000, 32, 3)
try:
    server.wait(models)
    for name in models:
        assert server.translate((name, http.samples("warmup")[0]))["status"] == 200
    serial = [server.translate(pair) for pair in pairs]
    concurrent = server.measure(pairs, 8)
    for a, b, c in zip(previous["results"], serial, concurrent["results"], strict=True):
        for field in ("model", "id", "text", "status"):
            assert a[field] == b[field] == c[field], (field, a, b, c)
    assert concurrent["success"] == len(serial)
    report = dict(version=version, affinity=mask, serial=serial, concurrent=concurrent)
    # One invalid input must not take a valid neighbour down with it.
    good = [(http.QY, r) for r in http.samples("dev")[:16]]
    invalid = [(http.QY, r) for r in http.samples("invalid")]
    jobs = good + invalid
    random.Random(20261223).shuffle(jobs)
    report["mixedValidity"] = server.measure(jobs, len(jobs))
    for row in report["mixedValidity"]["results"]:
        assert row["status"] == (400 if row["id"].startswith("invalid.") else 200), row
    report["recovery"] = server.translate(pairs[0])
    assert report["recovery"]["text"] == serial[0]["text"]
    (HERE / f"validation/mixed.{version}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print("Compared", len(serial), "jobs on", len(models), "models, mixed inputs",
          Counter(r["status"] for r in report["mixedValidity"]["results"]), flush=True)
finally:
    server.process.terminate()
    server.process.wait(20)
