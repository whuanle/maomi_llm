"""Run from the f081789 worktree with .NET 11, psutil and SacreBLEU 2.5.1."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import psutil

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "reference/data"


def digest(path):
    content = path.read_bytes()
    if path.suffix == ".jsonl":
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def cpu_model():
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0]
    return platform.processor()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--cpus", nargs=2, type=int, default=[12, 14])
    args = parser.parse_args()
    process = psutil.Process()
    process.cpu_affinity(args.cpus)
    assert sorted(args.cpus) == process.cpu_affinity()
    mask = sum(1 << cpu for cpu in args.cpus)
    env = dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="2")
    build = args.artifacts.resolve()
    build.mkdir(exist_ok=True, parents=True)
    raw = build / "results.jsonl"
    if raw.exists():
        parser.error("Choose an empty output directory.")
    subprocess.run(["dotnet", "build", HERE / "ClauseStudy.csproj", "-c", "Release",
                    "--artifacts-path", build, "--disable-build-servers", "-m:2"], check=True, env=env)
    folder = build / "bin/ClauseStudy/release"
    runner = folder / "ClauseStudy.dll"
    info = dict(platform=platform.platform(), cpus=process.cpu_affinity(), mask=mask,
                cpu=cpu_model(), python=platform.python_version(),
                sdk=subprocess.check_output(["dotnet", "--version"], text=True).strip(),
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip(),
                hashes={p.name: digest(p) for p in [args.model, args.model.with_name("spm.model"),
                        *folder.glob("*.dll"), *(DATA / f"{kind}.{pair}.jsonl"
                        for kind in ("segments", "long", "warmup") for pair in ("en-zh", "zh-en"))]})
    (build / "build.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    subprocess.run(["dotnet", runner, args.model, DATA, raw, str(mask)], check=True, env=env)
    subprocess.run([sys.executable, "-B", HERE / "audit.py", build], check=True)


if __name__ == "__main__":
    main()
