"""Normalize the native decoder queue report on Windows and Linux."""
import hashlib
import json


def normalize(raw, clients, cycle, driver, family, manifest, samples):
    meta, report = map(json.loads, raw.splitlines())
    summary = report["summary"]
    assert summary["clients"] == clients
    assembly = driver.parent / f"Maomi.LLM.Runtime.Translation.{family}.dll"
    summary.update(metadata=meta, cycle=cycle, assembly=hashlib.sha256(assembly.read_bytes()).hexdigest(),
                   manifest=hashlib.sha256(manifest.read_bytes()).hexdigest())
    for row, line in zip(report["results"], samples, strict=True):
        item = json.loads(line)
        assert row["id"] == item["id"]
        row.update(group=item["group"], source=item["source"], target=item["target"], chars=len(item["text"]))
        output = row["output"]
        if output:
            ids = output["ids"]
            n = output["prompt"]
            assert output["cache"] + 1 == len(ids)
            row["output"] = dict(text=output["text"], sourceTokens=output["source"], inputTokens=n,
                                 sourceIds=ids[:n], ids=ids[n:], generated=len(ids) - n, limit=output["forcedEos"])
    return report
