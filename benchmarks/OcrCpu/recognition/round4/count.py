"""Create an isolated instrumented driver to count skipped work. Run from repo root."""
import argparse
import subprocess
from pathlib import Path

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("models", type=Path)
parser.add_argument("data", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--affinity", default="400")
args = parser.parse_args()
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
file = Path("src/Maomi.LLM.Runtime.Ocr.PaddleCtc/WideProjection.cs")
source = file.read_text(encoding="utf-8")
marker = "int kept = width - skip;"
assert source.count(marker) == 1
injected = out / "CountProjection.cs"
injected.write_text(source.replace(marker, """
        int oldSkip = Maomi.LLM.Runtime.Kernels.X86.Avx2Convolution.RepeatedColumns(
            x, width, height, tile, out int _, ct);
        Console.Error.WriteLine($"projection {inputs} {outputs} {height} {oldSkip} {skip}");
        """ + marker), encoding="utf-8")
with out.joinpath("build.log").open("wb") as log:
    subprocess.run([
        "dotnet", "build", here.parent / "round2" / "Lines.csproj", "-c", "Release",
        "--artifacts-path", out / "obj", "-o", out / "bin", "-p:NuGetAudit=false",
        f"-p:CustomAfterMicrosoftCommonTargets={here / 'Columns.targets'}",
        f"-p:CountSource={injected}", "-m:2"], check=True, stdout=log)
lines = ["model,calls,moreSkipped,lessSkipped,originalFmas,newFmas"]
for size in ("small", "medium"):
    model = "pp-ocrv6-" + size + "-rec-safetensors"
    result = subprocess.run([
        "dotnet", out / "bin" / "Lines.dll", args.models, args.data, model,
        "1", "lines", args.affinity], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if result.returncode:
        raise SystemExit(result.stderr.decode(errors="replace"))
    records = [list(map(int, line.split()[1:])) for line in result.stderr.splitlines()
               if line.startswith(b"projection ")]
    # Same fixed graph for every row. The driver warms up on ten rows.
    calls = len(records) // 186
    if not calls or calls * 186 != len(records):
        raise ValueError(f"Unexpected projection count for {model}")
    timed = records[10 * calls:]
    more = sum(new > old for _, _, _, old, new in timed)
    less = sum(new < old for _, _, _, old, new in timed)
    old_ops = sum(i * o * h * (80 - old) for i, o, h, old, _ in timed)
    new_ops = sum(i * o * h * (80 - new) for i, o, h, _, new in timed)
    lines.append(f"{model},{len(timed)},{more},{less},{old_ops},{new_ops}")
print("\n".join(lines))
