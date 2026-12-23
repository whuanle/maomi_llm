"""Find the arrival rate where the shared HTTP queue starts growing."""
import argparse
import json
import os
import random

import http_bench as http
from run import HERE, LAB, exclusive
from traffic import measure, VERSION


def sweep(soak, refine):
    http.ROOT = LAB / f"http-arrival-{os.getpid()}"
    http.prepare([http.QY])
    inputs = http.samples("dev") + http.samples("dev", "zh-en")
    gold = {}
    for pair in ("en-zh", "zh-en"):
        path = HERE / f"quiet/qingyi.{pair}.dev100.b2.c8.w4.r0.base.json"
        gold.update({r["id"]: r["output"]["text"] for r in json.loads(path.read_bytes())["results"]})
    assert len(gold) == len(inputs) == 200
    rates = [24, 32, 40]
    repetitions = 3
    seed = 20261223
    prefix = "arrival"
    if refine:
        rates = [28, 30, 32]
        prefix = "refine"
    if soak:
        rates = [soak]
        repetitions = 300 * soak // len(inputs)
        seed += 9
        prefix = "soak"
    for cycle in range(len(rates)):
        jobs = []
        for repetition in range(repetitions):
            items = list(inputs)
            random.Random(seed + cycle * repetitions + repetition).shuffle(items)
            jobs.extend((http.QY, row) for row in items)
        with exclusive():
            server = http.Server(VERSION, 85, 30000, 32, 3)
            try:
                server.wait([http.QY])
                for pair in ("en-zh", "zh-en"):
                    for row in http.samples("warmup", pair):
                        assert server.translate((http.QY, row))["status"] == 200
                for hz in rates[cycle:] + rates[:cycle]:
                    name = f"{prefix}{hz}"
                    path = HERE / f"http/{name}.{VERSION}.c64.r{cycle}.json"
                    if path.exists():
                        results = json.loads(path.read_bytes())["results"]
                    else:
                        results = measure(server, name, jobs, hz, cycle=cycle)
                    assert [r["sourceId"] for r in results] == [row["id"] for _, row in jobs]
                    for row in results:
                        assert row["status"] in (200, 429, 504)
                        if row["status"] == 200:
                            assert row["text"] == gold[row["sourceId"]], row
            finally:
                server.process.terminate()
                server.process.wait(20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--soak", type=int, nargs="?", choices=[24, 30], const=24,
                      help="Submit mixed requests at the specified rate for five minutes.")
    mode.add_argument("--refine", action="store_true", help="Retest 32/s, adding intermediate 28/s and 30/s.")
    args = parser.parse_args()
    sweep(args.soak, args.refine)
