"""Add a runtime switch to a disposable copy for within-session comparisons."""
from pathlib import Path
from shutil import copy2, copytree, ignore_patterns
import sys

here = Path(__file__).resolve().parent
root = here.parents[1]
out = Path(sys.argv[1]).resolve()
if not out.is_relative_to(root / "artifacts"):
    raise ValueError("Choose a new subdirectory of artifacts")
out.mkdir(parents=True, exist_ok=False)
for name in ["Directory.Build.props", "Directory.Build.targets"]:
    copy2(root / name, out)
for project in ["Maomi.LLM.Runtime", "Maomi.LLM.Runtime.Onnx", "ModelKernels"]:
    copytree(root / "src" / project, out / project, ignore=ignore_patterns("bin", "obj"))
graph = out / "Maomi.LLM.Runtime.Onnx" / "CompiledGraph.cs"
source = graph.read_text(encoding="utf-8-sig")
marker = "else if (!TryStreamProjection("
if source.count(marker) != 1:
    raise ValueError("Projection dispatch changed")
graph.write_text(source.replace(marker, "else if (!PanelExperiment.Enabled || !TryStreamProjection(")
                 + "\npublic static class PanelExperiment { public static bool Enabled; }\n", encoding="utf-8")
app = out / "Probe"
app.mkdir()
copy2(here / "Program.cs", app)
(app / "Probe.csproj").write_text("""<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup><TargetFramework>$(MaomiAppFramework)</TargetFramework><OutputType>Exe</OutputType></PropertyGroup>
  <ItemGroup><ProjectReference Include="../Maomi.LLM.Runtime.Onnx/Maomi.LLM.Runtime.Onnx.csproj" /></ItemGroup>
</Project>
""", encoding="utf-8")
