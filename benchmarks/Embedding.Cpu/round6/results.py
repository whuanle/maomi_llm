from collections import defaultdict
from statistics import median
from run6 import lab, exp, summary
import json
import zipfile
import math
import shutil
import subprocess
import psutil

audit = lab.audit


def micro():
    variants = ("base", "stream", "blocked")
    groups = defaultdict(lambda: defaultdict(list))
    digests = defaultdict(set)
    for version in variants:
        for row in audit.read(exp / f"{version}-micro.csv"):
            key = tuple(row[k] for k in ("width", "rows", "cols", "fold"))
            groups[key][version].append(float(row["ms"]))
            digests[key].add(row["sha256"])
    assert len(groups) == 49
    result = []
    for key, timings in groups.items():
        assert len(digests[key]) == 1
        assert all(len(timings[v]) == 5 for v in variants)
        result.append(
            dict(zip(("width", "rows", "cols", "fold"), key))
            | {v: median(timings[v]) for v in variants}
        )
    audit.emit("micro.csv", result)


def queues():
    rows = []
    for tag, versions, rounds in [
        ("compare", ["base", "blocked"], 3),
        ("balance", ["fifo", "longest"], 2),
    ]:
        for m in lab.run.models[10:]:
            for r in range(rounds):
                stem = f"-{m}-doc-w4c8-r{r}-"
                for v in versions:
                    prefix = v + stem + tag
                    for ext in (".bin", ".tsv"):
                        assert audit.digest(exp / (prefix + ext)) == audit.digest(
                            exp / ("base" + stem + "compare" + ext)
                        )
                    req = audit.read(exp / tag / (prefix + ".csv"))
                    timing = audit.read(exp / tag / (prefix + ".time"))[0]
                    assert len(req) == 32 and sum(int(t["tokens"]) for t in req) == 7654
                    reference = audit.read(
                        exp / "compare" / ("base" + stem + "compare.csv")
                    )
                    for field in ("key", "tokens", "truncated", "dim"):
                        assert [t[field] for t in req] == [t[field] for t in reference]
                    assert all(t["truncated"] == "False" for t in req)
                    assert all(
                        float(t["submit"]) <= float(t["start"]) <= float(t["end"])
                        for t in req
                    )
                    end = sorted(float(t["end"]) for t in req)
                    assert [float(t["submit"]) for t in req] == [0] * 8 + end[:-8]
                    wait = [float(t["start"]) - float(t["submit"]) for t in req]
                    small = [w for w, t in zip(wait, req) if int(t["tokens"]) < 128]
                    latency = sorted(float(t["end"]) - float(t["submit"]) for t in req)
                    ms = float(timing["ms"])
                    rows.append(
                        dict(
                            group=tag,
                            model=m,
                            round=r,
                            version=v,
                            ms=ms,
                            cpuMs=timing["cpu"],
                            occupiedPct=round(float(timing["cpu"]) / (4 * ms) * 100, 2),
                            lastFourMs=round(end[-1] - end[-4], 3),
                            p95Ms=round(latency[math.ceil(0.95 * len(req)) - 1], 3),
                            maxWaitMs=round(max(wait), 3),
                            smallMedianWaitMs=round(median(small), 3),
                            smallMaxWaitMs=round(max(small), 3),
                            sha256=audit.digest(exp / (prefix + ".bin")),
                        )
                    )
    audit.emit("queues.csv", rows)


def archive():
    files = [*exp.glob("*-micro.csv"), exp / "cancellation.txt"]
    assert "PASS 90 byte comparisons" in (exp / "cancellation.txt").read_text()
    other = exp / "test-longonly"
    shutil.copytree(exp / "test", other, dirs_exist_ok=True)
    dll = lab.pkg.name + ".dll"
    shutil.copyfile(exp / "longonly" / dll, other / dll)
    report = subprocess.check_output(["dotnet", other / "Maomi.LLM.JevEmbed.Tests.dll"])
    assert b"PASS 90 byte comparisons" in report
    extra = exp / "longonly-cancellation.txt"
    extra.write_bytes(report)
    files.append(extra)
    for suite in ("documents", "long", "smoke"):
        result = exp / (suite + ".json")
        d = json.loads(result.read_bytes())
        assert d["Failed"] == 0 and d["Passed"] >= 6
        assert d["PackageHash"] == "dll:" + audit.digest(
            exp / "blocked" / (lab.pkg.name + ".dll")
        )
        files.append(result)
    for tag, n in (("compare", 24), ("balance", 8), ("repeat", 24)):
        assert len(list((exp / tag).glob("*.time"))) == n
        files.extend((exp / tag).glob("*.*"))
    with zipfile.ZipFile(
        exp / "records.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for f in sorted(files):
            z.write(f, f.relative_to(exp))


if __name__ == "__main__":
    psutil.Process().cpu_affinity([0, 2, 4, 6])
    micro()
    audit.audit("compare", 3, "blocked")
    summary.summarize("compare")
    queues()
    audit.audit("repeat", 3, "longonly")
    summary.summarize("repeat")
    archive()
