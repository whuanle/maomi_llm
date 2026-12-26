"""Rebuild the exact input order and verify paired output and client timelines."""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import random
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "reference/data"
GOLD = HERE.parent / "round6/results/index.8.fifo.json"
WEIGHT_SHA = "2f499211fe352913464be69365e2e5724f913051efb3ae2b6fd0fa617a4c0b60"


def digest(content):
    return hashlib.sha256(content).hexdigest()


def manifest(split, per_band, seed):
    rows = (SOURCE / f"{split}.en-zh.jsonl").read_text("utf8").splitlines()
    random.Random(seed).shuffle(rows)
    if split == "dev":
        rows = [
            r
            for g in range(1, 6)
            for r in [x for x in rows if json.loads(x)["group"] == f"q{g}"][:per_band]
        ]
        random.Random(seed).shuffle(rows)
    else:
        rows = sorted(rows, key=lambda line: len(json.loads(line)["text"]))[:3]
    return ("\n".join(rows) + "\n").encode("utf8")


def require(value, why):
    if not value:
        raise ValueError(why)


def summarize(report, cases, gold, policy, clients):
    require(
        report["policy"] == policy
        and report["clients"] == clients
        and 0 < report["permits"] <= 4,
        "settings",
    )
    rows = report["results"]
    require(
        len(rows) == len(cases) and len({r["id"] for r in rows}) == len(rows),
        "sample count",
    )
    received = {}
    for case, row in zip(cases, rows, strict=True):
        client = row["client"]
        require(
            0 <= client < clients
            and received.get(client, 0)
            <= row["sent"]
            <= row["admitted"]
            <= row["received"]
            <= 1000 * report["seconds"],
            "timeline",
        )
        received[client] = row["received"]
        require(row["id"] == case["id"] and row["window"] > 0, "routing")
        expected = gold[row["id"]]
        require(
            (row["text"], row["ids"], row["prompt"], row["limit"])
            == (
                expected["text"],
                expected["sourceIds"] + expected["ids"],
                expected["inputTokens"],
                False,
            )
            and row["cache"] + 1 == len(row["ids"])
            and not expected["limit"],
            "token drift " + row["id"],
        )
    require(len(received) == clients, "missing clients")
    windows = {}
    for row in rows:
        windows.setdefault(row["window"], []).append(row)
    require(len(windows) == report["windows"], "window count")
    retries = 0
    for window in windows.values():
        require(sum(row["cache"] for row in window) <= 3 * 671, "KV capacity")
        if policy == "fifo":
            require(
                len(window) <= 3 and len({row["admitted"] for row in window}) == 1,
                "non-atomic FIFO batch",
            )
        else:
            require(
                all(0 <= r["neighbours"] <= min(i, 2) for i, r in enumerate(window)),
                "active slots",
            )
        retries += sum(row["neighbours"] > 0 for row in window[3:])
    require(retries == report["refills"], "refill count")
    decode = sum(len(row["ids"]) - row["prompt"] - 1 for row in rows)
    require(math.ceil(decode / 3) <= report["steps"] <= decode, "decode steps")
    if policy == "fifo":
        require(
            sum(
                max(len(r["ids"]) - r["prompt"] - 1 for r in group)
                for group in windows.values()
            )
            == report["steps"],
            "FIFO decode steps",
        )
    # A client consumed a real result and sent another request while the same
    # model operation was still processing other rows.
    tails = {}
    for row in rows:
        window = row["window"]
        tails[window] = max(tails.get(window, 0), row["admitted"])
    previous = {}
    early = 0
    for row in rows:
        prior = previous.get(row["client"])
        if prior and row["sent"] < tails[prior["window"]]:
            early += 1
        previous[row["client"]] = row
    n = len(rows)

    def p(key, q):
        return sorted(r[key] - r["sent"] for r in rows)[math.ceil(n * q) - 1]

    return dict(
        policy=policy,
        clients=clients,
        count=n,
        rps=n / report["seconds"],
        p50=p("received", 0.5),
        p95=p("received", 0.95),
        p99=p("received", 0.99),
        queueP95=p("admitted", 0.95),
        cpuMs=report["cpuMs"] / n,
        cores=report["cpuMs"] / 1000 / report["seconds"],
        alloc=report["allocated"] / n,
        peakMiB=report["peak"] / 2**20,
        windows=report["windows"],
        steps=report["steps"],
        refills=report["refills"],
        early=early,
    )


def validate(folder):
    config = json.loads((folder / "config.json").read_bytes())
    require(
        config["weight"] == WEIGHT_SHA
        and config["reference"] == digest(GOLD.read_bytes()),
        "model or reference hash",
    )
    gold = {
        r["id"]: r["output"]
        for r in json.loads(GOLD.read_bytes())["results"]
        if r["status"] == "ok"
    }
    require(
        config["rounds"] > 0
        and len(set(config["cpus"])) == 4
        and 1 <= config["clients"] <= 32,
        "run settings",
    )
    require(len(gold) == 100 and 1 <= config["perBand"] <= 20, "reference coverage")
    rows = []
    for entry in config["runs"]:
        require(
            entry["file"] == f'{entry["seed"]}.{entry["policy"]}.json', "run filename"
        )
        path = folder / entry["file"]
        raw = path.read_bytes()
        require(digest(raw) == entry["sha256"], "report hash")
        data = manifest("dev", config["perBand"], entry["seed"])
        require(digest(data) == entry["manifest"], "corpus hash")
        cases = [json.loads(line) for line in data.splitlines()]
        summary = summarize(
            json.loads(raw), cases, gold, entry["policy"], config["clients"]
        )
        rows.append(dict(seed=entry["seed"], **summary))
    require(
        len(rows) == 2 * config["rounds"]
        and all(
            (r["seed"], r["policy"])
            == (config["seed"] + i // 2, ("fifo", "rolling")[(i + i // 2) % 2])
            for i, r in enumerate(rows)
        ),
        "run order",
    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    rows = validate(parser.parse_args().folder)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
