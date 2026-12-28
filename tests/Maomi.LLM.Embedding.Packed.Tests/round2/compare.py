"""Replay the two shipped kernels in one release process on a single Windows CPU."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
repo = here.parents[2]
src = "src/Maomi.LLM.Runtime.Embedding.Shared/PackedProjection.cs"
revision = "0cd05ad3a4294ad05fe50f248d67fe7ebabb806d"
mask = 1 << int(sys.argv[1])
env = dict(os.environ, DOTNET_PROCESSOR_COUNT="1", DOTNET_TieredCompilation="0")
old = subprocess.check_output(["git", "show", revision + ":" + src], cwd=repo).decode()
new = (repo / src).read_text(encoding="utf-8")
with tempfile.TemporaryDirectory(dir=sys.argv[2]) as temp:
    folder = Path(temp)
    for name, code in [("Base", old), ("Pair", new)]:
        code = code.replace("using Maomi.LLM.Runtime.Execution;", "")
        code = code.replace("class PackedProjection", "class " + name)
        code = code[:code.index("    internal static bool Supported")] + code[code.index("    internal static void Pack"):]
        (folder / (name + ".cs")).write_text(code, encoding="utf-8")
    shutil.copyfile(here / "Probe.cs.in", folder / "Program.cs")
    (folder / "Probe.csproj").write_text("""<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net11.0</TargetFramework>
    <ImplicitUsings>enable</ImplicitUsings>
    <EnableDefaultCompileItems>false</EnableDefaultCompileItems>
  </PropertyGroup>
  <ItemGroup><Compile Include="*.cs" /></ItemGroup>
</Project>""", encoding="utf-8")
    subprocess.run(["dotnet", "build", "-c", "Release", "-m:1", "--artifacts-path", str(folder),
                    "-p:UseSharedCompilation=false"], cwd=folder, env=env, check=True, stdout=sys.stderr)
    subprocess.run(["dotnet", folder / "bin/Probe/release/Probe.dll", str(mask)], env=env, check=True)
