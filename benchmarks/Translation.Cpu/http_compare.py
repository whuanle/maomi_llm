"""Rotate admission strategies per round while sharing CPU masks and permutations."""
import argparse
import json
import math
import random

import http_bench as http
from run import HERE, LAB, exclusive


def measure(label, version, batch, clients, cycle, inputs):
    path = HERE / f"http/{label}.{version}.c{clients}.r{cycle}.json"
    if not path.exists():
        model = inputs[0][0]
        host = http.Server(version, 85, 30000, 32, batch)
        try:
            host.wait([model])
            warm = [(model, row) for row in http.samples("warmup")]
            assert host.measure(warm, clients)["success"] == len(warm)
            results = host.measure(inputs, clients)
            results.update(version=version, mask=85, queue=32, timeout=30000, maxBatch=batch, cycle=cycle)
            path.with_suffix(".tmp").write_text(json.dumps(results, ensure_ascii=False), encoding="utf8")
            path.with_suffix(".tmp").replace(path)
        finally:
            host.process.terminate()
            host.process.wait(timeout=20)
    result = json.loads(path.read_bytes())
    assert result["success"] == len(inputs) and [r["id"] for r in result["results"]] == [i[1]["id"] for i in inputs]
    rows = result["results"]
    print(path.name, result["rate"], sorted(r["ms"] for r in rows)[math.ceil(.95 * len(rows)) - 1],
          sum(r["batch"] == 2 for r in rows), flush=True)
    return [r["text"] for r in rows]


def run(args):
    http.ROOT = LAB / ("http-comparison-" + args.label)
    http.prepare([http.QY])
    variants = [("individual", args.build, 1), ("pair", "web-pair", 2), ("rolling", args.build, 2)]
    for cycle in range(3):
        inputs = [(http.QY, row) for row in http.samples("dev")]
        random.Random(20261223 + cycle).shuffle(inputs)
        order = variants[cycle:] + variants[:cycle]
        with exclusive():
            for clients in args.clients:
                expected = None
                for name, version, size in order:
                    actual = measure(args.label + "-" + name, version, size, clients, cycle, inputs)
                    if expected is None:
                        expected = actual
                    assert actual == expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", default="web-flow")
    parser.add_argument("--label", default="rotation")
    parser.add_argument("--clients", nargs="+", type=int, default=[8, 32])
    run(parser.parse_args())
