"""Build a Windows x64 TorchScript backend for the existing reference host."""
import argparse
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REFERENCE = ROOT / "artifacts/ocr-cpu/reference"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stage_host(src):
    original = REFERENCE / "host-src"
    for file in original.glob("*.cs"):
        shutil.copy2(file, src)
    shutil.copy2(HERE / "TorchRequest.cs", src)
    engines = src / "Engines.cs"
    code = engines.read_text(encoding="utf-8-sig")
    marker = '        else throw new ArgumentException(engine);'
    if code.count(marker) != 1:
        raise ValueError("Unexpected Networks.Load implementation")
    engines.write_text(code.replace(marker, """        else if (engine == "torch")
        {
            var model = Own(new TorchRequest.Model(path, threads));
            for (int i = 0; i < workers; i++)
                requests[i] = Own(new TorchRequest(model, input, output));
        }
""" + marker), encoding="utf-8")

    # Use exactly the reference host's assemblies, including its managed ORT
    # dependency. Running torch does not require ORT or OpenVINO native binaries.
    project = (original / "Host.csproj").read_text(encoding="utf-8-sig")
    host = (REFERENCE / "host").as_posix()
    project = project.replace("../../base/", host + "/")
    package = '<PackageReference Include="Microsoft.ML.OnnxRuntime.Managed" Version="1.32.0" />'
    if project.count(package) != 1:
        raise ValueError("Expected generated Host.csproj before staging")
    project = project.replace(package, f'<Reference Include="{host}/Microsoft.ML.OnnxRuntime.dll" />\n'
                                      f'    <Reference Include="{host}/System.Numerics.Tensors.dll" />')
    # Recover the worktree's C# language, nullable and implicit-using defaults.
    project = project.replace("<PropertyGroup>", '<Import Project="' +
                              (ROOT / "Directory.Build.props").as_posix() + '" />\n  <PropertyGroup>')
    (src / "Host.csproj").write_text(project, encoding="utf-8")


def vc_environment(work):
    vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    root = subprocess.check_output([vswhere, "-latest", "-products", "*", "-requires",
                                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                    "-property", "installationPath", "-utf8"], encoding="utf-8").strip()
    vcvars = Path(root) / "VC/Auxiliary/Build/vcvars64.bat"
    if not vcvars.is_file():
        raise FileNotFoundError(vcvars)
    env = dict(os.environ, TMP=str(work), TEMP=str(work), VSLANG="1033")
    lines = subprocess.check_output(["cmd.exe", "/d", "/u", "/c", "call vcvars64.bat >nul && set"],
                                    cwd=vcvars.parent, env=env, encoding="utf-16-le")
    return dict(line.split("=", 1) for line in lines.splitlines() if "=" in line and not line.startswith("="))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("G:/ocr-six/bridge"))
    args = parser.parse_args()
    work = args.work.resolve()
    src, dest = work / "host-src", work / "bin"
    for directory in (src, dest):
        directory.mkdir(exist_ok=True, parents=True)

    torch = Path(find_spec("torch").origin).parent
    lib = torch / "lib"
    stage_host(src)
    env = vc_environment(work)
    cl = shutil.which("cl.exe", path=next(v for k,v in env.items() if k.lower() == "path"))
    native = [cl, "/std:c++17", "/EHsc", "/bigobj", "/MD", "/O2", "/LD", "/DNDEBUG", "/utf-8",
              "/I" + str(torch / "include"), "/I" + str(torch / "include/torch/csrc/api/include"),
              str(HERE / "torch_bridge.cpp"), "/link", "/OUT:" + str(dest / "ocr_torch.dll"),
              "/LIBPATH:" + str(lib), "torch_cpu.lib", "torch.lib", "c10.lib"]
    subprocess.run(native, cwd=work, env=env, check=True)
    managed = ["dotnet", "build", str(src / "Host.csproj"), "-c", "Release", "-o", str(dest),
               "-m:1", "-p:NuGetAudit=false", "-p:UseSharedCompilation=false"]
    subprocess.run(managed, cwd=work, check=True)
    for name in ("torch_cpu", "torch", "c10", "asmjit", "fbgemm", "libiomp5md", "uv"):
        shutil.copy2(lib / (name + ".dll"), dest)
    shutil.copy2(REFERENCE / "host/libSkiaSharp.dll", dest)
    files = [*src.glob("*.cs"), src / "Host.csproj", HERE / "torch_bridge.cpp", HERE / "build.py",
             *dest.glob("*.dll")]
    report = dict(torch=str(torch), version=(torch / "version.py").read_text(encoding="utf-8"),
                  native=native, managed=managed, sha256={f.name: digest(f) for f in files})
    (dest / "bridge.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(dest / "Host.dll")


if __name__ == "__main__":
    main()
