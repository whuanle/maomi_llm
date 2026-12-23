"""Exercise the shared Streaming harness against the two opt-in adapters."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run import LAB, WEIGHTS

OUTPUT = HERE / "stream"
BIN = LAB / "encoder/scheduling/bin/Runner/release"


def build(folder):
    source = (HERE.parent / "Streaming/Program.cs").read_text(encoding="utf8")
    for family in ("M2M100", "Marian"):
        adapter = family + "TranslationRuntime.Adapter"
        if source.count(adapter) != 1:
            raise ValueError("Unexpected Streaming adapter for " + family)
        source = source.replace(adapter, family + "TranslationRuntime.PackedAdapter")
    source = source.replace("MaxCpuConcurrency = 4", "MaxCpuConcurrency = 2")
    (folder / "Program.cs").write_text(source, encoding="utf8")
    (folder / "StreamProbe.csproj").write_text(f"""<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <TargetFramework>net11.0</TargetFramework>
    <OutputType>Exe</OutputType>
    <ImplicitUsings>enable</ImplicitUsings>
    <Nullable>enable</Nullable>
  </PropertyGroup>
  <ItemGroup>
    <Reference Include="{BIN.as_posix()}/Maomi.LLM.Runtime*.dll" />
  </ItemGroup>
</Project>
""", encoding="utf8")
    subprocess.run(["dotnet", "build", folder, "-c", "Release", "-p:NuGetAudit=false", "-v:q"], check=True)
    return folder / "bin/Release/net11.0/StreamProbe.dll"


def verify(model, path):
    business = HERE / "quality" / f"{model}.en-zh.business.base.json"
    dev = HERE.parent / "matrix" / f"{model}.en-zh.dev100.b2.c8.w4.r0.base.json"
    expected = {r["id"]: r["output"] for file in (business, dev) for r in json.loads(file.read_bytes())["results"]}
    rows = json.loads(path.read_bytes())
    if len(rows) != 9 or len({r["id"] for r in rows}) != 9:
        raise ValueError("Expected one warm-up and eight requests")
    for row in rows:
        if not row["exact"] or row["progress"] or row["ids"] != row["tokens"]:
            raise ValueError("Unexpected stream data for " + row["id"])
        baseline = json.loads(dev.read_bytes())["summary"]["first"] if row["split"] == "warmup" else expected[row["id"]]
        if row["text"] != baseline["text"] or row["tokens"] != baseline["ids"]:
            raise ValueError("Synchronous baseline differs for " + row["id"])
    print(model, len(rows), "streams agree with synchronous baseline", flush=True)


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LAB / "encoder") as temp:
        driver = build(Path(temp))
        for model in ("marian-f16", "small100", "m2m100"):
            output = OUTPUT / (model + ".json")
            if not output.exists():
                stage = Path(temp) / output.name
                subprocess.run(["dotnet", driver, model.split("-")[0], WEIGHTS[model],
                                HERE.parent / "reference/data", stage, "1280"],
                               env=dict(os.environ, DOTNET_TieredCompilation="0"), check=True)
                verify(model, stage)
                stage.replace(output)
            else:
                verify(model, output)
