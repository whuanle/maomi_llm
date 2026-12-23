"""Check every grouped logit against an independent full-width projection outside the timing build."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from vocabulary_build import HERE, MODEL, ROOT, RUNNER, rewrite

sys.path.insert(0, str(HERE.parent))
from run import WEIGHTS

DIAGNOSTIC = """
public static class ProjectionCheck
{
    public static long[] Batches { get; } = new long[9];
    public static bool UsesFma;
    public static long Comparisons;
    public static long Differences;
    public static double MaxAbs;
}
"""

CHECK = """
            if (!_failed)
            {
                ProjectionCheck.Batches[Rows]++;
                for (int column = 0; column < Columns; column += Chunk)
                {
                    int width = Math.Min(Chunk, Columns - column);
                    var tile = Tile(column, width);
                    for (int r = 0; r < Rows; r++)
                    {
                        var expected = _owners[r]!.Serial.AsSpan(column, width);
                        var grouped = tile.Slice(r * width, width);
                        ProjectionCheck.Comparisons += width;
                        for (int j = 0; j < width; j++)
                        {
                            if (BitConverter.SingleToInt32Bits(expected[j]) == BitConverter.SingleToInt32Bits(grouped[j]))
                                continue;
                            ProjectionCheck.Differences++;
                            double error = Math.Abs((double)expected[j] - grouped[j]);
                            ProjectionCheck.MaxAbs = Math.Max(ProjectionCheck.MaxAbs, error);
                        }
                    }
                }
            }
"""


def build(out):
    targets = ["<Project>", """<ItemGroup Condition="'$(MSBuildProjectName)' == 'Maomi.LLM.Runtime.Translation.Marian'">"""]
    targets.append(rewrite(out, MODEL / "MarianModel.cs", [
        ("        if (vocabulary?.TrySubmit(hidden) == true)",
         """        if (vocabulary is not null)
            Affine(14, 13, hidden, vocabulary.Serial, 1, 512, 65001, ct);
        if (vocabulary?.TrySubmit(hidden) == true)""")]))
    targets.append(rewrite(out, MODEL / "MarianVocabularyBatch.cs", [
        ("internal sealed class MarianVocabularyBatch", DIAGNOSTIC + "internal sealed class MarianVocabularyBatch"),
        ("internal volatile int Result;", "internal readonly float[] Serial = new float[Columns];\n        internal volatile int Result;"),
        ("            for (int row = 0; row < Rows; row++)\n                _owners[row]!.Result",
         CHECK + "            for (int row = 0; row < Rows; row++)\n                _owners[row]!.Result")]))
    targets.extend(["</ItemGroup>", """<ItemGroup Condition="'$(MSBuildProjectName)' == 'Runner'">"""])
    targets.append(rewrite(out, RUNNER / "Program.cs", [
        ("MaxControlledBytes = 8L << 30, MaxCpuConcurrency = cores",
         """MaxControlledBytes = 8L << 30, MaxCpuConcurrency = cores,
            CpuKernels = new() { Fma = Environment.GetEnvironmentVariable("CHECK_FMA") == "1"
                ? Maomi.LLM.Runtime.Execution.FmaMode.Auto : Maomi.LLM.Runtime.Execution.FmaMode.Disabled }"""),
        ("var model = _loader.Load(path);", "var model = _loader.Load(path); ProjectionCheck.UsesFma = model.Kernels.UsesFma;"),
        ("    family, path, clients, workers, affinity, cores, beam,",
         """    numeric = new { ProjectionCheck.UsesFma, ProjectionCheck.Batches, ProjectionCheck.Comparisons, ProjectionCheck.Differences,
        ProjectionCheck.MaxAbs },
    family, path, clients, workers, affinity, cores, beam,""")]))
    targets.extend(["</ItemGroup>", "</Project>"])
    path = out / "check-logits.targets"
    path.write_text("\n".join(targets), encoding="utf8")
    subprocess.run(["dotnet", "build", RUNNER, "-c", "Release", "--artifacts-path", out, "-v:q",
                    "-p:NuGetAudit=false", "-p:BatchedMarian=true",
                    f"-p:CustomAfterMicrosoftCommonTargets={path}"], check=True, cwd=ROOT)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    build(out)
    data = HERE.parent / "reference/data"
    expected = json.loads((HERE / "quality/marian-f32.en-zh.business.base.json").read_bytes())
    baseline = {r["id"]: r["output"] for r in expected["results"]}
    for fma in (True, False):
        path = out / f"numeric-{int(fma)}.json"
        command = ["dotnet", out / "bin/Runner/release/Runner.dll", "marian", WEIGHTS["marian-f32"],
                   data / "business.en-zh.jsonl", data / "warmup.en-zh.jsonl", path, 8, 8, 1280, 1, 2]
        subprocess.run(list(map(str, command)), check=True, stdout=subprocess.DEVNULL,
                       env=dict(os.environ, CHECK_FMA=str(int(fma)), DOTNET_TieredCompilation="0"))
        report = json.loads(path.read_bytes())
        meta = report["summary"]
        check = meta["numeric"]
        print(fma, check)
        if not meta["avx2"] or check["usesFma"] != fma or meta["success"] != 20 or meta["remainingBudget"] != 0:
            raise ValueError("Unexpected dispatch, failures or resource leak")
        rows = sum(i * count for i, count in enumerate(check["batches"]))
        if not sum(check["batches"][2:]) or check["comparisons"] != rows * 65001 or check["differences"]:
            raise ValueError("Projection mismatch or missing multi-row coverage")
        if fma and any(baseline[row["id"]] != row["output"] for row in report["results"]):
            raise ValueError("Translation changed")
        (HERE / f"quality/vocabulary-logits-fma{int(fma)}.json").write_bytes(path.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out.resolve())
