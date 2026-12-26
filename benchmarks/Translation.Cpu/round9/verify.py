"""Verify public continuous BF16 output against the archived FIFO reference."""
import collections
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round7"))
from audit import GOLD, manifest, require


def verify(path):
    report = json.loads(path.read_bytes())
    rows = report["results"]
    expected = {
        r["id"]: r["output"]
        for r in json.loads(GOLD.read_bytes())["results"]
        if r["status"] == "ok"
    }
    cases = [json.loads(line) for line in manifest("dev", 8, 20261227).splitlines()]
    clients = {}
    elapsed = []
    for sample, row in zip(cases, rows, strict=True):
        key = row["id"]
        answer = expected[key]
        require(key == sample["id"], "routing")
        require(
            row["text"] == answer["text"]
            and row["ids"] == answer["sourceIds"] + answer["ids"]
            and row["prompt"] == answer["inputTokens"]
            and not row["limit"] and not answer["limit"]
            and row["cache"] + 1 == len(row["ids"]), "output " + key)
        require(1 <= row["peakBatchSize"] <= 3, "width")
        client = row["client"]
        sent, received = row["sent"], row["received"]
        require(0 <= client < 8 and clients.get(client, 0) <= sent <= received
                <= report["seconds"] * 1000, "timing")
        clients[client] = received
        elapsed.append((received - sent) / 1000)
    count = len(rows)
    require(len(clients) == 8 and count == 40, "population")
    require(0 < report["permits"] <= 4 and report["revisionDelta"] == 4, "windows and permits")
    elapsed.sort()
    print("PASS", count, "rows, widths", dict(collections.Counter(r["peakBatchSize"] for r in rows)))
    print(f"sentences/s {count / report['seconds']:.4f}, "
          f"P50 {elapsed[math.ceil(count * .50) - 1]:.2f} s, "
          f"P95 {elapsed[math.ceil(count * .95) - 1]:.2f} s, "
          f"CPU {report['cpuMs']/count:.1f} ms/row, "
          f"cores {report['cpuMs']/1000/report['seconds']:.2f}, "
          f"allocated {report['allocated']/count/2**20:.2f} MiB/row, "
          f"peak {report['peak']/2**20:.1f} MiB")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "continuous.json")
