"""Check isolation, disconnects and direction changes against the real local endpoint."""
import concurrent.futures
from http.client import HTTPConnection
import json
import os
import random
import socket
import time

import http_bench as http
from run import HERE, LAB, exclusive


def pending_request(server, row, model=http.PLAMO):
    conn = HTTPConnection("127.0.0.1", server.port, timeout=180)
    body = dict(model=model, input=row["text"], source="en", target="zh-hans" if model == http.PLAMO else "zh")
    conn.request("POST", "/v1/translations", json.dumps(body).encode(),
                 {"Authorization": "Bearer " + server.key, "Content-Type": "application/json"})
    return conn


def abort(conn):
    conn.sock.shutdown(socket.SHUT_RDWR)
    conn.close()


def disconnect(server, early):
    rows = http.samples("business")
    # Send the next three short rows while the first long request owns the model.
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        blocking = pool.submit(server.translate, (http.PLAMO, http.samples("dev")[-1]))
        time.sleep(.12)
        first = pool.submit(server.translate, (http.PLAMO, rows[0]))
        time.sleep(.04)
        connection = pending_request(server, rows[1])
        last = pool.submit(server.translate, (http.PLAMO, rows[3]))
        if early:
            abort(connection)
        lead = blocking.result()
        if not early:
            time.sleep(.06)
            abort(connection)
        outputs = [first.result(), last.result()]
    assert lead["status"] == 200 and all(r["status"] == 200 for r in outputs)
    expected = 2 if early else 3
    assert all(r["batch"] == expected for r in outputs), (early, lead, outputs)
    return dict(blocker=lead, survivors=outputs, disconnected=rows[1]["id"])


def cancel_pair(server, early):
    # One full-width PLaMo computation leaves the four QingYi workers queued.
    # Keep the peer rows close in token length so every worker can collect one.
    rows = sorted(http.samples("dev"), key=lambda row: row["refTokens"])[-18:-10]
    with concurrent.futures.ThreadPoolExecutor(max_workers=9) as pool:
        blocker = pool.submit(server.translate, (http.PLAMO, http.samples("dev")[-1]))
        time.sleep(.12)
        pending = [pool.submit(server.translate, (http.QY, row)) for row in rows[:4]]
        time.sleep(.05)
        connection = pending_request(server, rows[4], http.QY)
        pending.extend(pool.submit(server.translate, (http.QY, row)) for row in rows[5:])
        if early:
            abort(connection)
        lead = blocker.result()
        if not early:
            time.sleep(.03)
            abort(connection)
        survivors = [job.result() for job in pending]
    assert lead["status"] == 200 and all(r["status"] == 200 for r in survivors)
    paired = sum(r["batch"] == 2 for r in survivors)
    assert paired == (6 if early else 7), (early, survivors)
    return dict(blocker=lead, survivors=survivors, disconnected=rows[4]["id"])


def exercise(server):
    for name in (http.QY, http.PLAMO):
        assert server.translate((name, http.samples("warmup")[0]))["status"] == 200
    tests = dict(whileQueued=disconnect(server, True), whileGenerating=disconnect(server, False))
    assert [r["text"] for r in tests["whileQueued"]["survivors"]] == [
        r["text"] for r in tests["whileGenerating"]["survivors"]]
    tests.update(pairQueued=cancel_pair(server, True), pairGenerating=cancel_pair(server, False))
    assert [r["text"] for r in tests["pairQueued"]["survivors"]] == [
        r["text"] for r in tests["pairGenerating"]["survivors"]]
    pairs = []
    for direction in ("en-zh", "zh-en"):
        rows = http.samples("business", direction)
        for index in (0, 1, 5, 11, 12, 14, 15, 18):
            pairs.append((http.PLAMO if index in (0, 1, 5) else http.QY, rows[index]))
    random.Random(20261223).shuffle(pairs)
    serial = [server.translate(pair) for pair in pairs]
    mixed = server.measure(pairs, 8)
    for a, b in zip(serial, mixed["results"], strict=True):
        assert a["status"] == b["status"] == 200 and a["id"] == b["id"] and a["text"] == b["text"], (a, b)
    tests.update(serial=serial, mixed=mixed)
    return tests


if __name__ == "__main__":
    http.ROOT = LAB / ("http-service-" + str(os.getpid()))
    ids = [http.QY, http.PLAMO]
    http.prepare(ids)
    with exclusive():
        version = os.environ.get("MT_WEB", "web-pair")
        host = http.Server(version, 85, 120000, 32, 3)
        try:
            host.wait(ids)
            result = exercise(host)
            (HERE / f"validation/service-cases.{version}.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
            print("PASS partial cancellation and 16 mixed-model, mixed-direction jobs.")
        finally:
            host.process.terminate()
            host.process.wait(20)
