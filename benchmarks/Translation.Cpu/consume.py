"""Validate the packed QingYi assembly with an isolated local PackageReference feed."""
import os
from pathlib import Path
import subprocess
import tempfile

from run import HERE, LAB, WEIGHTS

root = HERE.parents[1]
work = Path(tempfile.mkdtemp(dir=LAB, prefix="qingyi-consumer-"))
feed = work / "packages"
version = "0.1.5-translationcheck"
for package in ("Maomi.LLM.Runtime", "Maomi.LLM.Runtime.Translation.QingYi"):
    subprocess.run(["dotnet", "pack", root / "src" / package, "-c", "Release", "--artifacts-path",
                    work / "artifacts", "-o", feed, "-p:NuGetAudit=false",
                    f"-p:MaomiPackageVersion={version}", "-v:q"], check=True)
(work / "Check.csproj").write_text(f"""<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFrameworks>net8.0;net9.0;net10.0;net11.0</TargetFrameworks>
    <EnableDefaultCompileItems>false</EnableDefaultCompileItems>
    <UseAppHost>false</UseAppHost>
  </PropertyGroup>
  <ItemGroup>
    <Compile Include="Program.cs" />
    <PackageReference Include="Maomi.LLM.Runtime.Translation.QingYi" Version="[{version}]" />
  </ItemGroup>
</Project>""", encoding="utf-8")
(work / "Program.cs").write_text("""using System;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Models.Translation.QingYi;
using var translator = QingYiTranslationRuntime.Load(args[0]);
var text = translator.Translate("The server uses TCP port 8080.", "en", "zh");
if (!text.Contains("8080") || !text.Contains("TCP")) throw new Exception(text);
var result = translator.RunBatch(["Wait.", "The server uses TCP port 8080.", "Hello!"], "en", "zh");
if (result.Count != 3 || result[1].Text != text) throw new Exception("Unexpected batch result");
Console.WriteLine($"{Environment.Version} AVX2={Avx2.IsSupported} batch={result.Count} {text}");
""", encoding="utf-8")
cache = subprocess.check_output(["dotnet", "nuget", "locals", "global-packages", "--list"],
                                text=True).strip().split(": ", 1)[1]
env = dict(os.environ, NUGET_PACKAGES=str(work / "local-cache"))
subprocess.run(["dotnet", "build", "Check.csproj", "-c", "Release", "--source", feed, "--source", cache,
                "-p:NuGetAudit=false", "-v:q"], cwd=work, env=env, check=True)
reports = []
for framework in ("net8.0", "net9.0", "net10.0", "net11.0"):
    binary = work / "bin/Release" / framework / "Check.dll"
    line = subprocess.check_output(["dotnet", binary, WEIGHTS["qingyi"]], cwd=work, env=env)
    reports.append(line.decode("utf-8").strip())
    print(reports[-1], flush=True)
(HERE / "validation").mkdir(exist_ok=True)
(HERE / "validation/consumer.txt").write_text("\n".join(reports) + "\n", encoding="utf-8")
