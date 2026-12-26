"""Inject deterministic first-use barriers in temporary copies of both model packages."""
import os
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

out = Path(__file__).resolve().parent
repo = out.parents[2]
artifacts = repo / "artifacts"
artifacts.mkdir(exist_ok=True)
work = Path(tempfile.mkdtemp(prefix="bert-race-", dir=artifacts))
env = dict(os.environ, DOTNET_PROCESSOR_COUNT="2", DOTNET_TieredCompilation="0")


def inject(target, point, instrument):
    s = target.read_text(encoding="utf-8")
    if s.count(point) != 1:
        raise ValueError("First-use instrumentation point changed")
    target.write_text(s.replace(point, instrument), encoding="utf-8")


for suffix in ("Bert", "MiniLM"):
    folder = repo / "src" / ("Maomi.LLM.Runtime.Embedding." + suffix)
    csproj = ET.parse(next(folder.glob("*.csproj")))
    files = [p for p in folder.rglob("*.cs") if not {"obj", "bin"}.intersection(p.parts)]
    files += [(folder / item.attrib["Include"]).resolve() for item in csproj.findall(".//Compile")]
    for p in files:
        # The shared implementations compile once for this temporary diagnostic.
        q = work / p.name
        if q.exists() and p.read_bytes() != q.read_bytes():
            q = work / (suffix + p.name)
        shutil.copyfile(p, q)
(work / "Race.csproj").write_text("""<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <TargetFramework>net11.0</TargetFramework><OutputType>Exe</OutputType>
    <IsPackable>false</IsPackable><AllowUnsafeBlocks>true</AllowUnsafeBlocks>
  </PropertyGroup>
  <ItemGroup>
    <ProjectReference Include="../../src/Maomi.LLM.Runtime/Maomi.LLM.Runtime.csproj"/>
    <ProjectReference Include="../../src/Maomi.LLM.Runtime.Embedding/Maomi.LLM.Runtime.Embedding.csproj"/>
  </ItemGroup>
</Project>
""", encoding="utf-8")
shutil.copyfile(out / "Race.cs.in", work / "Program.cs")
# Pause the owner after writing its first 16-channel panel while holding the lock.
point = "packed[panel + k * 16 + lane] = weights[panel + lane * width + k];"
inject(work / "PackedProjection.cs", point, point + "\n            BarrierProbe.Hold();")
inject(work / "BertPackedWeights.cs",
       "while (!Monitor.TryEnter(_gate, 2)) ct.ThrowIfCancellationRequested();",
       "while (!Monitor.TryEnter(_gate, 2)) { BarrierProbe.Waiting.Set(); ct.ThrowIfCancellationRequested(); }")
subprocess.run(["dotnet", "build", "-c", "Release", "-m:1", "-p:UseSharedCompilation=false"],
               cwd=work, env=dict(env, DOTNET_PROCESSOR_COUNT="1"), check=True)
subprocess.run(["dotnet", work / "bin/Release/net11.0/Race.dll",
                Path(os.getenv("EMBED_LAB", "G:/embed-lab")) / "models", out / "race.csv"],
               cwd=work, env=env, check=True)
print(work)
