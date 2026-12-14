"""Build a disposable benchmark tree. No changes to shipping assemblies or projects."""
from pathlib import Path
from shutil import copy2, copytree, ignore_patterns
import sys

here = Path(__file__).resolve().parent
root = here.parents[1]
out = Path(sys.argv[1]).resolve()
if not out.is_relative_to(root / "artifacts"):
    raise ValueError("Use a new subdirectory of artifacts")
out.mkdir(parents=True, exist_ok=False)
for name in ["Directory.Build.props", "Directory.Build.targets"]:
    copy2(root / name, out)
core = Path("src/Maomi.LLM.Runtime")
onnx = Path("src/Maomi.LLM.Runtime.Onnx")
tests = Path("tests/Maomi.LLM.Onnx.Tests")
for project in [core, onnx, tests, Path("src/ModelKernels")]:
    copytree(root / project, out / project, ignore=ignore_patterns("obj", "bin", "__pycache__"))


def change(file, old, new):
    dest = out / file
    text = dest.read_text("utf-8-sig")
    if text.count(old) != 1:
        raise ValueError(f"Source changed in {file}: {old}")
    dest.write_text(text.replace(old, new), "utf-8")


copy2(here / "Slice.cs", out / core)
copy2(here / "SliceChecks.cs", out / tests)
change(core / "Execution/CpuScheduler.cs", "sealed class CpuScheduler", "sealed partial class CpuScheduler")
session = onnx / "OnnxTokenModel.cs"
change(session, "private int _state;", """private int _state;
    private static readonly int Interval = int.Parse(Environment.GetEnvironmentVariable("SLICE_INTERVAL") ?? "0");
    private static readonly int Minimum = int.Parse(Environment.GetEnvironmentVariable("SLICE_MINIMUM") ?? "256");""")
change(session, "            _loader.CpuScheduler.Execute(new Request(this, inputs, output), static (r, ct) => r.Run(ct), cancellationToken);",
       """            var request = new Request(this, inputs, output);
            if (Interval > 0 && Inputs[0].Elements >= Minimum)
                _loader.CpuScheduler.ExecuteSliced(request, static (r, slice, ct) => r.Run(ct, slice, Interval), cancellationToken);
            else
                _loader.CpuScheduler.Execute(request, static (r, ct) => r.Run(ct, default, 0), cancellationToken);""")
change(session, "internal void Run(CancellationToken ct)", "internal void Run(CancellationToken ct, CpuScheduler.Slice slice, int interval)")
change(session, "session._arena, ct);", "session._arena, ct, slice: slice, interval: interval);")
graph = onnx / "CompiledGraph.cs"
change(graph, "int? stop = null)", "int? stop = null, CpuScheduler.Slice slice = default, int interval = 0)")
change(graph, "int count = stop ?? code.Length;", "int count = stop ?? code.Length, attention = 0;")
# This MiniLM graph has one Softmax per layer. Only lengths >= 128 use
# the fused TokenAttention operator, so exercise both execution paths.
change(graph, "var n = code[i];", """var n = code[i];
            if (interval > 0 && n.Op is Op.TokenAttention or Op.Softmax)
            {
                if (attention != 0 && attention % interval == 0) slice.Checkpoint(ct);
                attention++;
            }""")
change(tests / "Program.cs", 'if (args is ["--projections", var projectionDirectory])',
       """if (args is ["--slice-checks"]) { SliceChecks.Run(); return; }
if (args is ["--projections", var projectionDirectory])""")
stress = tests / "MiniLmStressTests.cs"
change(stress, 'high_water,peak_compute"', 'high_water,peak_compute,handoffs"')
change(stress, '{scheduler.HighWaterCompute}"', '{scheduler.HighWaterCompute},{scheduler.Handoffs}"')
