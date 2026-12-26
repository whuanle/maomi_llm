"""Recheck default vectors against round 8 and exercise both Web settings."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round8"))
import web
import results

OUT = web.DATA = web.ROOT / "artifacts/r9"


def check_default():
    from run9 import old

    run = old.run
    run.lab, run.out = OUT, OUT / "default"
    run.out.mkdir(exist_ok=True)
    with ZipFile(HERE.parent / "round8/records.zip") as z:
        expected = {(x["model"], x["key"]): x for x in results.rows(z.read("default/quality-vectors.csv"))
                    if x["version"] == "full" and x["reference"] == "base"}
    checks = []
    for model in web.MODELS:
        for mode, count in (("doc", 32), ("query", 100)):
            run.execute(model, mode, "full", 4, 8, 0, mask="5500", tag="-default")
            name = f"full-{model}-{mode}-w4c8-r0-default"
            rows = results.rows((OUT / (name + ".csv")).read_bytes())
            vectors = (OUT / (name + ".bin")).read_bytes()
            n = 0
            for row in rows:
                ref = expected.pop((model, row["key"]))
                end = n + int(row["dim"]) * 4
                if (row["tokens"] != ref["tokens"] or row["dim"] != ref["dim"]
                        or row["truncated"] != "False" or sha256(vectors[n:end]).hexdigest() != ref["sha256"]):
                    raise ValueError(row["key"])
                n = end
            if n != len(vectors) or len(rows) != count:
                raise ValueError(name)
            checks.append(dict(model=model, mode=mode, count=count, sha256=sha256(vectors).hexdigest()))
    if expected:
        raise ValueError("Missing default inputs")
    (OUT / "default.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf8")


def check_web():
    with tempfile.TemporaryDirectory(dir=OUT) as name:
        folder = Path(name)
        web.prepare(folder)
        runs = [web.run(folder, flag, default_version="full", packed_versions={"jevembed-kalm-mini": "base"})
                for flag in (False, True)]
        (OUT / "web.json").write_text(json.dumps(runs, indent=2) + "\n", encoding="utf8")


def verify():
    with ZipFile(HERE.parent / "round8/records.zip") as z:
        prior = results.rows(z.read("default/quality-rounds.csv"))
        expected = {(x["model"], x["mode"]): (int(x["requests"]), x["sha256"])
                    for x in prior if x["version"] == "full" and x["reference"] == "base"}
    checks = json.loads((HERE / "default.json").read_bytes())
    if len(checks) != 4 or expected != {(x["model"], x["mode"]): (x["count"], x["sha256"]) for x in checks}:
        raise ValueError("Unexpected default output digests")
    runs = json.loads((HERE / "web.json").read_bytes())
    previous = json.loads((HERE.parent / "round8/web.json").read_bytes())[0]
    if [x["packed"] for x in runs] != [False, True] or runs[0]["results"] != previous["results"]:
        raise ValueError("Unexpected default Web results")
    with ZipFile(HERE / "records.zip") as z:
        current = {(x["model"], x["key"]): x for x in results.rows(z.read("compare/quality-vectors.csv"))
                   if x["round"] == "0"}
    for run in runs:
        cap = run["capacity"]
        if (len(run["results"]) != 16 or cap["submittedVectors"] != 16 or cap["rejected"]
                or cap["expired"] or not 0 < cap["peakCompute"] <= 4):
            raise ValueError("Unexpected Web request counters")
    for x, y in zip(runs[0]["results"], runs[1]["results"], strict=True):
        row = current[x["model"], x["key"]]
        if (any(x[k] != y[k] for k in ("model", "key", "tokens"))
                or y["sha256"] != row["refSha256" if y["model"] == "jevembed-kalm-mini" else "sha256"]
                or y["tokens"] != int(row["tokens"])):
            raise ValueError("Unexpected Web result")
    print("PASS 264 default vector digests and 32 Web responses")


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify"]:
        verify()
    else:
        check_default()
        check_web()
