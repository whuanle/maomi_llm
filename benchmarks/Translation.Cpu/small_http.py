"""Compare the serialized and shared SMALL-100 service using the same CPU budget."""
import argparse
import json
import random

import http_bench as http
from http_compare import measure
from run import HERE, LAB, exclusive


def run(args):
    model = "small100"
    http.ROOT = LAB / "http-small"
    http.prepare([model])
    for cycle in range(args.rounds):
        inputs = [(model, row) for row in http.samples("dev")]
        random.Random(20261223 + cycle).shuffle(inputs)
        native = HERE / f"light-final/{model}.en-zh.dev100.b2.c8.w4.r0.base.json"
        original = {r["id"]: r["output"]["text"] for r in json.loads(native.read_bytes())["results"]}
        for clients in args.clients:
            with exclusive():
                versions = ["web-pair", args.build] if clients == 8 else [args.build]
                for version in (versions if cycle % 2 == 0 else versions[::-1]):
                    outputs = measure("small", version, 1, clients, cycle, inputs)
                    assert outputs == [original[item["id"]] for _, item in inputs]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", default="web-small")
    parser.add_argument("--clients", type=int, nargs="+", default=[8])
    parser.add_argument("--rounds", type=int, default=3)
    run(parser.parse_args())
