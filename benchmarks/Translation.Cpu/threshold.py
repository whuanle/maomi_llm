"""Vary the number of MACs required to borrow idle CPUs, keeping input IDs fixed."""
import json
import os
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

import psutil
from run import HERE, LAB, WEIGHTS, exclusive

FAMILY = "Maomi.LLM.Runtime.Translation.QingYi"
ROOT = HERE.parents[1]
DATA = HERE / "reference/data"


def build(macs):
    if macs == 8:
        return LAB / "pair/bin/Runner/release/Runner.dll"
    trial = LAB / f"threshold-{macs}"
    src = ROOT / "src" / FAMILY
    copy = trial / FAMILY
    copy.mkdir(exist_ok=True, parents=True)
    for path in src.glob("*.cs"):
        shutil.copyfile(path, copy / path.name)
    project = FAMILY + ".csproj"
    text = (src / project).read_text(encoding="utf8")
    (copy / project).write_text(text.replace('Include="../', f'Include="{ROOT.as_posix()}/src/'), encoding="utf8")
    shutil.copyfile(ROOT / "Directory.Build.props", trial / "Directory.Build.props")
    worker = copy / "Linear.Workers.cs"
    code = worker.read_text(encoding="utf8")
    pattern = "rows < 8 * 1024 * 1024"
    assert code.count(pattern) == 1
    worker.write_text(code.replace(pattern, f"rows < {macs} * 1024 * 1024"), encoding="utf8")
    output = trial / "build"
    subprocess.run(["dotnet", "build", copy / project, "-c", "Release", "-f", "net11.0", "--artifacts-path",
                    output, "-m:2", "-v:q", "-p:NuGetAudit=false"], check=True)
    host = output / "bin/Runner/release"
    shutil.copytree(LAB / "pair/bin/Runner/release", host, dirs_exist_ok=True)
    shutil.copyfile(next((output / "bin" / FAMILY).rglob(f"{FAMILY}.dll")), host / f"{FAMILY}.dll")
    return host / "Runner.dll"


def compare():
    psutil.Process().cpu_affinity([18, 19])
    levels = [8, 4, 2, 1]
    binaries = {n: build(n) for n in levels}
    psutil.Process().cpu_affinity([0, 2, 4, 6])
    output = HERE / "threshold"
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LAB) as folder:
        manifest = Path(folder) / "tune.jsonl"
        for pair in ("en-zh", "zh-en"):
            for cycle in range(3):
                source = (DATA / f"tune.{pair}.jsonl").read_bytes().splitlines()
                random.Random(20261223 + cycle).shuffle(source)
                manifest.write_bytes(b"\n".join(source) + b"\n")
                oracle = None
                with exclusive():
                    for level in levels[cycle:] + levels[:cycle]:
                        target = output / f"qingyi.{pair}.tune40.b2.c1.w1.r{cycle}.mac{level}.json"
                        if not target.exists():
                            cmd = ["dotnet", binaries[level], "qingyi", WEIGHTS["qingyi"], manifest,
                                   DATA / f"warmup.{pair}.jsonl", target.with_suffix(".tmp"), 1, 1, 85, 2, 4]
                            subprocess.run(list(map(str, cmd)), check=True, stdout=subprocess.DEVNULL,
                                           env=dict(os.environ, DOTNET_TieredCompilation="0"))
                            target.with_suffix(".tmp").replace(target)
                        raw = json.loads(target.read_bytes())
                        rows = [(r["id"], r["status"], r["output"]) for r in raw["results"]]
                        if oracle is None:
                            oracle = rows
                        assert rows == oracle and raw["summary"]["success"] == 40
                        s = raw["summary"]
                        print(target.name, s["rate"], s["p95"], s["cpuMs"], flush=True)


if __name__ == "__main__":
    compare()
