"""Isolated model-local GELU trial with the original scalar exponential and rounding."""
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile

import psutil
from run import HERE, LAB, WEIGHTS, exclusive


def variant():
    root = HERE.parents[1]
    trial = LAB / "activation-source"
    family = "Maomi.LLM.Runtime.Translation.QingYi"
    target = trial / family
    target.mkdir(parents=True, exist_ok=True)
    for source in (root / "src" / family).glob("*.cs"):
        shutil.copyfile(source, target / source.name)
    project = f"{family}.csproj"
    code = (root / "src" / family / project).read_text(encoding="utf8")
    (target / project).write_text(code.replace('Include="../', f'Include="{root.as_posix()}/src/'), encoding="utf8")
    shutil.copyfile(root / "Directory.Build.props", trial / "Directory.Build.props")
    source = target / "Transformer.cs"
    text = source.read_text(encoding="utf8")
    start = text.index("        // GELU")
    end = text.index("        Residual(layer.Down", start)
    method = """
    private static void Gelu(Span<float> values)
    {
        // Preserve scalar MathF.Exp. Both the main activation and the decoder
        // workspace consist of complete vectors of the hidden dimension.
        Span<float> exp = stackalloc float[Vector<float>.Count];
        var one = Vector<float>.One;
        var sign = new Vector<float>(-0.0f);
        var half = new Vector<float>(0.5f);
        var root = new Vector<float>(0.7071067812f);
        var scale = new Vector<float>(0.3275911f);
        var c1 = new Vector<float>(1.061405429f);
        var c2 = new Vector<float>(1.453152027f);
        var c3 = new Vector<float>(1.421413741f);
        var c4 = new Vector<float>(0.284496736f);
        var c5 = new Vector<float>(0.254829592f);
        foreach (ref var value in System.Runtime.InteropServices.MemoryMarshal.Cast<float, Vector<float>>(values))
        {
            var a = Vector.Abs(value) * root;
            var t = one / (one + scale * a);
            var p = ((((c1 * t - c2) * t + c3) * t - c4) * t + c5) * t;
            (-a * a).CopyTo(exp);
            for (int i = 0; i < exp.Length; i++) exp[i] = MathF.Exp(exp[i]);
            var magnitude = Vector.Abs(one - p * new Vector<float>(exp));
            value = value * half * (one + (magnitude | (value & sign)));
        }
    }
"""
    text = text[:start] + "        Gelu(_scratch.AsSpan(0, rows * Hidden));\n" + text[end:]
    text = text.replace("    private void FeedForward(", method + "\n    private void FeedForward(")
    source.write_text(text, encoding="utf8")
    output = LAB / "activation"
    subprocess.run(["dotnet", "build", target / project, "-c", "Release", "-f", "net11.0",
                    "--artifacts-path", output, "-m:2", "-v:q", "-p:NuGetAudit=false"], check=True)
    host = output / "bin/Runner/release"
    shutil.copytree(LAB / "release/bin/Runner/release", host, dirs_exist_ok=True)
    shutil.copyfile(next((output / "bin" / family).rglob(f"{family}.dll")), host / f"{family}.dll")


def compare():
    data = HERE / "reference/data"
    output = HERE / "activation"
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LAB) as directory:
        manifest = Path(directory) / "tune.jsonl"
        for clients in (1, 8):
            with exclusive():
                for index in range(3):
                    items = (data / "tune.en-zh.jsonl").read_bytes().splitlines()
                    random.Random(20261223 + index).shuffle(items)
                    manifest.write_bytes(b"\n".join(items) + b"\n")
                    previous = None
                    builds = ["release", "activation"]
                    for build in (builds if index % 2 == 0 else builds[::-1]):
                        path = output / f"{build}.c{clients}.r{index}.json"
                        if not path.exists():
                            command = ["dotnet", LAB / build / "bin/Runner/release/Runner.dll", "qingyi",
                                       WEIGHTS["qingyi"], manifest, data / "warmup.en-zh.jsonl", path,
                                       clients, min(4, clients), 85, 2, 4]
                            subprocess.run(list(map(str, command)), check=True, stdout=subprocess.DEVNULL,
                                           env=dict(os.environ, DOTNET_TieredCompilation="0"))
                        result = json.loads(path.read_bytes())
                        current = [(r["id"], r["status"], r["output"]) for r in result["results"]]
                        if previous is not None:
                            assert current == previous
                        previous = current
                        summary = result["summary"]
                        print(path.name, summary["rate"], summary["p95"], summary["cpuMs"], flush=True)


if __name__ == "__main__":
    proc = psutil.Process()
    original = proc.cpu_affinity()
    proc.cpu_affinity(original[-2:])
    variant()
    proc.cpu_affinity(original)
    compare()
