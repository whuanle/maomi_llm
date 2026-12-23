"""Replay distinct community questions against a running Maomi Web instance.

Set MAOMI_API_KEY in the environment. Each client sends its next request as
soon as its previous one completes. Compare with a --concurrency 1 run using
the same model list, plan and server configuration.
"""

import argparse
import hashlib
import http.client
import json
import math
import os
import statistics
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from urllib.parse import urlsplit

from community_report import check_plan

MODELS = ["jevos-v4", "jevos-v4-q4", "jevos-v5", "verdict-small", "watt-flash-0.1"]


def payload(model, case):
    question = case["question"]
    if model.startswith("jevos-"):
        return "decisions", dict(
            model=model, evidence=case["evidence"], question=question
        )
    # The classification endpoint supplies a fixed instruction. Preserve the
    # full evidence and include the question in each candidate label.
    labels = [question + " No", question + " Yes"]
    return "classifications", dict(model=model, input=case["evidence"], labels=labels)


def validate(body, request):
    if not isinstance(body, dict):
        raise ValueError("Expected a JSON object")
    if "labels" in request:
        if body["label"] not in request["labels"]:
            raise ValueError("Unexpected classification label")
        score = body["confidence"]
    else:
        if type(body["answer"]) is not bool:
            raise ValueError("Expected a binary answer")
        score = body["yesProbability"]
    if type(score) not in (float, int) or not 0 <= score <= 1:
        raise ValueError("Invalid probability")


def send(connection, prefix, headers, model, case, index, round_id):
    endpoint, request = payload(model, case)
    data = json.dumps(request, ensure_ascii=False).encode()
    row = dict(
        id=case["id"],
        model=model,
        round=round_id,
        index=index,
        status=0,
        queueMs=None,
        output=None,
    )
    start = time.perf_counter()
    try:
        connection.request("POST", prefix + "/v1/" + endpoint, data, headers)
        response = connection.getresponse()
        row["status"] = response.status
        raw = response.read()
        queue = response.getheader("X-Maomi-Queue-Ms")
        if queue is not None:
            ms = float(queue)
            if not math.isfinite(ms) or ms < 0:
                raise ValueError("Invalid queue time")
            row["queueMs"] = ms
        if response.status == 200:
            body = json.loads(raw)
            validate(body, request)
            row["output"] = body
    except (http.client.HTTPException, OSError, ValueError, KeyError, TypeError) as exc:
        # Do not persist request headers or raw server error bodies.
        row["error"] = type(exc).__name__
        connection.close()
    row["ms"] = (time.perf_counter() - start) * 1000
    return row


def quantiles(values):
    times = sorted(values)
    if not times:
        return None
    return dict(
        count=len(times),
        p50=statistics.median(times),
        p95=times[math.ceil(len(times) * 0.95) - 1],
        p99=times[math.ceil(len(times) * 0.99) - 1],
    )


def summarize(rows, seconds):
    ok = [r for r in rows if r["output"] is not None]
    return dict(
        requests=len(rows),
        succeeded=len(ok),
        successRate=len(ok) / len(rows),
        statuses=dict(Counter(str(r["status"]) for r in rows)),
        errors=dict(Counter(r["error"] for r in rows if "error" in r)),
        successRps=len(ok) / seconds,
        attemptedRps=len(rows) / seconds,
        latencyMs=quantiles(r["ms"] for r in ok),
        queueMs=quantiles(r["queueMs"] for r in ok if r["queueMs"] is not None),
        rejectedMs=quantiles(r["ms"] for r in rows if r["status"] == 429),
    )


def verify(rows, reference, digest):
    if reference["planSha256"] != digest:
        raise ValueError("Reference uses a different question plan")
    expected = {}
    for row in reference["records"]:
        if row["output"] is not None:
            key = row["model"], row["id"]
            if expected.setdefault(key, row["output"]) != row["output"]:
                raise ValueError(f"Inconsistent reference for {key}")
    mismatches = []
    checked = 0
    for row in rows:
        if row["output"] is None:
            continue
        key = row["model"], row["id"]
        checked += 1
        if expected.get(key) != row["output"]:
            mismatches.append(
                dict(
                    model=row["model"],
                    id=row["id"],
                    round=row["round"],
                    missing=key not in expected,
                )
            )
    return dict(checked=checked, mismatches=mismatches)


def cpu_seconds(process):
    times = process.cpu_times()
    return times.user + times.system


def measure(args, plan, connect, prefix, headers, process):
    # One persistent HTTP connection per worker. Wait for each round to finish
    # before replaying any case in the next round.
    local = threading.local()
    connections = []

    def worker(index, case, round_id):
        if not hasattr(local, "connection"):
            local.connection = connect()
            connections.append(local.connection)
        model = args.models[index % len(args.models)]
        return send(local.connection, prefix, headers, model, case, index, round_id)

    rows = []
    if process:
        peak_rss = process.memory_info().rss
        cpu_start = cpu_seconds(process)
    start = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            for rnd, order in enumerate(plan["orders"][: args.rounds]):
                jobs = [
                    pool.submit(worker, i, plan["cases"][k], rnd)
                    for i, k in enumerate(order[: args.limit])
                ]
                if process:
                    pending = jobs
                    while pending:
                        _, pending = wait(pending, timeout=0.1)
                        peak_rss = max(peak_rss, process.memory_info().rss)
                rows.extend(job.result() for job in jobs)
    finally:
        for connection in connections:
            connection.close()
    seconds = time.perf_counter() - start
    summary = summarize(rows, seconds)
    summary["seconds"] = seconds
    if process:
        summary["meanCpuCores"] = (cpu_seconds(process) - cpu_start) / seconds
        summary["peakSampledRssBytes"] = peak_rss
    summary["byModel"] = {
        model: summarize([row for row in rows if row["model"] == model], seconds)
        for model in sorted({row["model"] for row in rows})
    }
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Server base URL without /v1")
    parser.add_argument("questions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument(
        "--pid", type=int, help="Sample the Web server process using psutil"
    )
    parser.add_argument("--reference", type=Path, help="Prior successful serial run")
    args = parser.parse_args()
    api_key = os.environ.get("MAOMI_API_KEY")
    if not api_key:
        parser.error("Set MAOMI_API_KEY")
    url = urlsplit(args.url)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
    ):
        parser.error(
            "Expected an HTTP(S) base URL without credentials, query or fragment"
        )
    raw = args.questions.read_bytes()
    plan = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    check_plan(plan)
    if not plan["warmup"] or not 1 <= args.rounds <= len(plan["orders"]):
        parser.error("Specify available plan rounds and a non-empty warmup set")
    if not 1 <= args.limit <= 100 or args.concurrency <= 0:
        parser.error("Use --limit 1..100 and a positive concurrency")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Use a finite positive socket timeout")
    if args.output.resolve() in (
        args.questions.resolve(),
        args.reference and args.reference.resolve(),
    ):
        parser.error("Use separate input and output files")
    reference = json.loads(args.reference.read_bytes()) if args.reference else None
    process = None
    if args.pid is not None:
        import psutil

        process = psutil.Process(args.pid)

    def connect():
        client = (
            http.client.HTTPSConnection
            if url.scheme == "https"
            else http.client.HTTPConnection
        )
        return client(url.hostname, url.port, timeout=args.timeout)

    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + api_key}
    prefix = url.path.rstrip("/")
    conn = connect()
    try:
        for model in dict.fromkeys(args.models):
            for index, case in enumerate(plan["warmup"]):
                result = send(conn, prefix, headers, model, case, index, -1)
                if result["output"] is None:
                    raise SystemExit(f"Warmup failed for {model}: {result}")
    finally:
        conn.close()
    summary, rows = measure(args, plan, connect, prefix, headers, process)
    if reference is not None:
        summary["reference"] = verify(rows, reference, digest)
    report = dict(
        planSha256=digest,
        models=args.models,
        concurrency=args.concurrency,
        rounds=args.rounds,
        limit=args.limit,
        timeout=args.timeout,
        summary=summary,
        records=rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf8")
    print(json.dumps({k: v for k, v in summary.items() if k != "byModel"}))
    if (
        summary["errors"]
        or summary["succeeded"] == 0
        or summary.get("reference", {}).get("mismatches")
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
