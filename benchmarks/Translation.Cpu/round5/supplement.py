"""Run sequentially on the Linux host, after linux.py main."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

from linux import ROOT, MODELS, runtime

RESULTS = ROOT / "results"
ENV = dict(os.environ, PYTHONPATH=str(ROOT / "env"), DOTNET_TieredCompilation="0")
VERSIONS = ["r4final", "r5final"]


def receipts():
    def digest(path):
        with path.open("rb") as data:
            return hashlib.file_digest(data, "sha256").hexdigest().upper()

    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    siblings = [Path(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list").read_text().strip()
                for i in (0, 2, 4, 6)]
    if len(set(siblings)) != 4:
        raise ValueError("Need four physical cores")
    environment = dict(platform=platform.platform(), distribution=platform.freedesktop_os_release()["PRETTY_NAME"],
                       python=platform.python_version(), cpu=cpu, siblings=siblings,
                       wheels=sorted(p.name for p in (ROOT / "wheels").glob("*.whl")))
    weights = {name: digest(ROOT / path) for name, path in MODELS.items()}
    builds = {}
    for version in ("r4final", "r5oldpool", "r5pool", "r5final", "r5reduce",
                    "r5combined", "r5assist", "r5coop", "r5wait"):
        folder = ROOT / version
        if (folder / "Runner.dll").exists():
            builds[folder.name] = {name: digest(folder / name) for name in
                                   ["Runner.dll", "Maomi.LLM.Runtime.dll",
                                    "Maomi.LLM.Runtime.Translation.Marian.dll",
                                    "Maomi.LLM.Runtime.Translation.M2M100.dll"]}
    for name, data in (("builds", builds), ("weights", weights), ("environment", environment)):
        path = RESULTS / (name + ".json")
        if path.exists():
            saved = json.loads(path.read_bytes())
            if name == "environment":
                saved["wheels"].sort()
            if saved != data:
                raise ValueError(f"Mixed test data for {name}")
            continue
        path.write_text(json.dumps(data, indent=2) + "\n")


def documents():
    dest = RESULTS / "documents"
    dest.mkdir(exist_ok=True)
    for cycle in range(3):
        for version in VERSIONS[::1 if cycle % 2 == 0 else -1]:
            path = dest / f"{version}.{cycle}.json"
            if path.exists():
                continue
            with tempfile.TemporaryDirectory(dir=ROOT) as folder:
                host = runtime(version)
                local = Path(folder)
                # The self-contained apphost resolves Runner.dll beside the executable.
                for source in host.parent.iterdir():
                    if source.name != "Runner.dll":
                        os.link(source, local / source.name)
                shutil.copyfile(ROOT / (version + ".Documents.dll"), local / "Runner.dll")
                command = [local / host.name, ROOT / MODELS["marian-f32"], ROOT / "data", local / "result.json"]
                if version == "r5final":
                    command.append("pool")
                subprocess.run(command, env=ENV, check=True)
                (local / "result.json").replace(path)
                print(path.name, sum(row["ms"] for row in json.loads(path.read_bytes())), flush=True)


def tune_ct2():
    for model in MODELS:
        family = model.split("-")[0]
        for size, inter, intra in [(4, 2, 2), (4, 1, 4), (8, 1, 4)]:
            cmd = [sys.executable, "-B", ROOT / "converted_batch.py", "--model", family, "--weights", ROOT,
                   "--converted", ROOT, "--out", RESULTS / "ct2", "--split", "tune", "--cycle", 0,
                   "--lock", ROOT / "ct2.lock", "--config", size, inter, intra, "--cpus", "0,2,4,6"]
            result = subprocess.run(list(map(str, cmd)), env=dict(ENV, CT2_VERBOSE="1"),
                                    check=True, capture_output=True, text=True)
            log = [line.split("[info]")[-1].strip() for line in (result.stdout + result.stderr).splitlines()
                   if any(key in line for key in ("Selected ISA:", "SGEMM backend:", "Selected compute type:"))]
            dest = RESULTS / "ct2" / f"{family}.{size}.{inter}.{intra}.txt"
            if log:
                dest.write_text("\n".join(log) + "\n")
            path = dest.parent / "tune" / f"{family}.float32.tune.en-zh.40.batch{size}.w{inter}x{intra}.c8.r0.json"
            print(path.name, json.loads(path.read_bytes())["summary"]["rate"], flush=True)


def scale():
    for clients, sessions, rounds in [(8, 4, 3), (1, 1, 1), (32, 8, 1)]:
        command = [sys.executable, "-B", ROOT / "linux.py", "scale", "--split", "tune", "--clients", clients,
                   "--sessions", sessions, "--rounds", rounds, "--versions", *VERSIONS]
        subprocess.run(list(map(str, command)), check=True, env=ENV)


if __name__ == "__main__":
    receipts()
    documents()
    tune_ct2()
    scale()
