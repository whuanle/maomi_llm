"""Create a private build with per-operation wall timers for a single detector session."""
import argparse
from pathlib import Path
import shutil
import subprocess


def instrument(path):
    source = path.read_text(encoding="utf-8-sig")
    pos = source.index("    internal void Execute(")
    begin = source.index("        int count = stop ?? code.Length;", pos)
    start = source.index("            var n = code[i];", begin)
    end = source.index("\n        }\n    }", start)
    source = source[:pos] + """
    private int _calls;
    private readonly long[] _cost = new long[code.Length];
    private readonly int[] _last = new int[code.Length];
""" + source[pos:begin] + """
        if (++_calls == 1)
            AppDomain.CurrentDomain.ProcessExit += (_, _) =>
            {
                for (int k = 0; k < code.Length; k++)
                {
                    if (_cost[k] == 0) continue;
                    var op = code[k];
                    double us = _cost[k] * 1e6 / System.Diagnostics.Stopwatch.Frequency / (_calls - 1);
                    Console.Error.WriteLine($"{k},{_last[k]},{op.Op},{string.Join('x', op.Shape)},{us:F2}");
                }
            };
""" + source[begin:start] + """
            int first = i;
            long stamp = System.Diagnostics.Stopwatch.GetTimestamp();
            try {
""" + source[start:end] + """
            } finally {
                if (_calls > 1)
                {
                    _cost[first] += System.Diagnostics.Stopwatch.GetTimestamp() - stamp;
                    _last[first] = i;
                }
            }""" + source[end:]
    path.write_text(source, encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    for item in ("Directory.Build.props", "Directory.Build.targets", "global.json", "README.md"):
        shutil.copyfile(root / item, folder / item)
    bench = Path("benchmarks/OcrCpu/page-round2")
    for item in (bench, Path("src")):
        shutil.copytree(root / item, folder / item, ignore=shutil.ignore_patterns("bin", "obj", "__pycache__"))
    instrument(folder / "src/Maomi.LLM.Runtime.Onnx/CompiledGraph.cs")
    subprocess.run(["dotnet", "build", bench, "-c", "Release", "-m:2", "-p:NuGetAudit=false",
                    "-o", "profile"], cwd=folder, check=True)


if __name__ == "__main__":
    main()
