"""Exercise the live Web queue with isolated copies of two catalog models."""

import argparse
import http.client
import json
import os
import secrets
import shutil
import socket
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path

DECIDE = "/v1/decisions"
CAPACITY = "/admin/decisions/capacity"
JEVOS = ("jevos-v4", "jevos-v4-q4", "jevos-v5")


@contextmanager
def server(dll, models, timeout_ms, model, int8):
    with tempfile.TemporaryDirectory(prefix="maomi-decisions-") as folder:
        root = Path(folder)
        (root / "enabled").mkdir()
        for name in (model, "verdict-small"):
            shutil.copytree(models / name, root / "models" / name)
            (root / "enabled" / name).touch()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        admin, api = secrets.token_hex(24), secrets.token_hex(24)
        env = dict(
            os.environ,
            MAOMI_DATA=folder,
            MAOMI_ADMIN_KEY=admin,
            MAOMI_API_KEY=api,
            MAOMI_DECISION_CPU="1",
            MAOMI_DECISION_WORKERS="1",
            MAOMI_DECISION_QUEUE="2",
            MAOMI_DECISION_QUEUE_MS=str(timeout_ms),
            MAOMI_DECISION_INT8="1" if int8 else "0",
            MAOMI_DECISION_PREPACK="0",
            ASPNETCORE_URLS=f"http://127.0.0.1:{port}",
            Logging__LogLevel__Default="Error",
            DOTNET_TieredCompilation="0",
        )

        def request(path, body=None, key=admin, leave_open=False):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=40)
            data = None if body is None else json.dumps(body)
            conn.request(
                "GET" if body is None else "POST",
                path,
                data,
                {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
            )
            if leave_open:
                return conn
            try:
                res = conn.getresponse()
                raw = res.read()
                return res.status, json.loads(raw) if raw else None, res.headers
            finally:
                conn.close()

        proc = subprocess.Popen(["dotnet", dll], env=env)
        try:
            for _ in range(400):
                if proc.poll() is not None:
                    raise RuntimeError("Test server exited")
                try:
                    if len(request("/v1/models")[1]) == 2:
                        break
                except OSError:
                    pass
                time.sleep(0.1)
            else:
                raise TimeoutError(
                    f"Expected local {model} and verdict-small catalog files"
                )
            assert request(CAPACITY, key=api)[0] == 401
            yield request
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=15)


def wait_for(call, **expected):
    deadline = time.monotonic() + 10
    while True:
        stats = call(CAPACITY)[1]
        assert (
            stats["peakCompute"] <= 1 and stats["running"] <= 1 and stats["queued"] <= 2
        )
        if all(stats[k] == v for k, v in expected.items()):
            return stats
        if time.monotonic() > deadline:
            raise TimeoutError((expected, stats))
        time.sleep(0.005)


def make_question(model, index, length=1):
    return dict(
        model=model,
        evidence=" Snow." * length,
        question=f"Was there snow on day {index}?",
    )


def check_busy(result):
    status, _, headers = result
    assert status == 429 and headers["Retry-After"] == "1"
    return float(headers["X-Maomi-Queue-Ms"])


def wait_for_model(call, model, expected):
    deadline = time.monotonic() + 30
    while True:
        status, models, _ = call("/admin/models")
        assert status == 200
        state = next(item["state"] for item in models if item["id"] == model)
        if state == expected:
            return
        if state == "failed" or time.monotonic() >= deadline:
            raise RuntimeError((model, expected, state))
        time.sleep(0.05)


def exercise(call, pool, model):
    question = partial(make_question, model)
    status, original, _ = call(DECIDE, question(1))
    assert status == 200
    first = pool.submit(call, DECIDE, question(2, 220))
    wait_for(call, activeCompute=1)
    pending = call(DECIDE, question(3), leave_open=True)
    wait_for(call, queued=1)
    classify = dict(
        model="verdict-small",
        input="Refund this payment.",
        labels=["billing", "product"],
    )
    # A long older request keeps the two admission windows distinguishable,
    # even when the capacity probe itself is delayed by the busy worker.
    second = pool.submit(call, DECIDE, question(6, 150))
    wait_for(call, queued=2)
    second_queued = time.monotonic()
    check_busy(call(DECIDE, question(4)))
    assert call(DECIDE, dict(question(5), evidence=""))[0] == 400
    pending.close()
    wait_for(call, queued=1)
    third_sent = time.monotonic()
    third = pool.submit(call, "/v1/classifications", classify)
    wait_for(call, queued=2)
    assert first.result()[0] == 200
    status, answer, headers = second.result()
    assert status == 200 and "yesProbability" in answer
    status, answer, later = third.result()
    assert status == 200 and answer["label"] in classify["labels"]
    second_wait = float(headers["X-Maomi-Queue-Ms"])
    third_wait = float(later["X-Maomi-Queue-Ms"])
    assert second_wait > 0 and third_wait > 0
    # The decision was already queued at the capacity observation.
    # The replacement classifier could not have queued before submission.
    # Bound admission times instead of assuming HTTP responses arrive in order.
    assert second_queued + second_wait / 1000 < third_sent + third_wait / 1000, (
        "Replacement classifier bypassed the older decision or FIFO is inconclusive",
        second_wait,
        third_wait,
    )
    wait_for(call, running=0, queued=0, rejected=1, expired=0)

    active = call(DECIDE, question(7, 219), leave_open=True)
    wait_for(call, activeCompute=1)
    active.close()
    wait_for(call, running=0, activeCompute=0)
    assert call(DECIDE, question(8))[0] == 200

    resident = call(CAPACITY)[1]["controlledBytes"]
    running = pool.submit(call, DECIDE, question(9, 218))
    wait_for(call, activeCompute=1)
    waiting = pool.submit(call, DECIDE, question(10))
    wait_for(call, queued=1)
    assert call(f"/admin/models/{model}/disable", {})[0] == 202
    assert waiting.result()[0] == 409
    assert call(DECIDE, question(11))[0] == 409
    assert running.result()[0] == 200
    wait_for_model(call, model, "local")
    assert call(CAPACITY)[1]["controlledBytes"] < resident
    assert call(f"/admin/models/{model}/enable", {})[0] == 202
    wait_for_model(call, model, "active")
    status, reloaded, _ = call(DECIDE, question(1))
    assert status == 200 and reloaded == original
    print(
        "PASS shared FIFO queue, overload, disconnect, cancellation, reuse, unload and reload",
        wait_for(call, running=0, queued=0, activeCompute=0),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll", type=Path)
    parser.add_argument(
        "models",
        type=Path,
        help="Catalog root containing the selected JevOS model and verdict-small",
    )
    parser.add_argument("--model", choices=JEVOS, default=JEVOS[0])
    parser.add_argument("--int8", action="store_true")
    args = parser.parse_args()
    question = partial(make_question, args.model)
    with ThreadPoolExecutor(max_workers=3) as pool:
        with server(args.dll, args.models, 30000, args.model, args.int8) as call:
            exercise(call, pool, args.model)
        with server(args.dll, args.models, 100, args.model, args.int8) as call:
            running = pool.submit(call, DECIDE, question(12, 215))
            wait_for(call, activeCompute=1)
            assert check_busy(call(DECIDE, question(13))) >= 90
            assert running.result()[0] == 200
            assert call(DECIDE, question(14))[0] == 200
            print(
                "PASS timeout and recovery",
                wait_for(call, queued=0, running=0, expired=1),
            )


if __name__ == "__main__":
    main()
