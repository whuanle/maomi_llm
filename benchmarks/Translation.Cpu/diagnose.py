"""Replay exact token IDs outside formal timing; verify the timed runner produced identical text."""
import json
import os
from pathlib import Path
import subprocess
from run import HERE, LAB, WEIGHTS

output = HERE / "trace"
output.mkdir(exist_ok=True)
for pair in ("en-zh", "zh-en"):
    for version in ("base", "v4"):
        binary = LAB / f"prof-{version}/build/bin/Profile/release/Profile.dll"
        manifest = HERE / f"reference/data/dev.{pair}.jsonl"
        with (output / f"{pair}.{version}.jsonl").open("w", encoding="utf8") as stream:
            subprocess.run(["dotnet", binary, WEIGHTS["qingyi"], manifest, "1024"], check=True,
                           env=dict(os.environ, DOTNET_TieredCompilation="0"), stdout=stream)
        profile = {r["id"]: r for r in map(json.loads, (output / f"{pair}.{version}.jsonl").read_bytes().splitlines())}
        report = json.loads((HERE / "fifo" / f"qingyi.{pair}.dev100.b2.c8.w4.r0.{version}.json").read_bytes())
        for row in report["results"]:
            trace = profile[row["id"]]
            actual = row["output"]
            assert actual["text"] == trace["result"]["Text"] and actual["limit"] == trace["result"]["ReachedTokenLimit"]
            assert actual["generated"] == len(trace["Ids"]) and actual["inputTokens"] == len(trace["Source"])
            actual.update(ids=trace["Ids"], sourceIds=trace["Source"])
        report["summary"]["idsFromSeparateReplay"] = True
        (output / f"{pair}.{version}.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf8")
        if version == "base":
            original = profile
        else:
            assert all(original[k][key] == r[key] for k, r in profile.items() for key in ("Ids", "Source", "result"))
        print(pair, version, len(profile), flush=True)
