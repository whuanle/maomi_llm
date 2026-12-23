"""Instrument an isolated source copy to capture the exact input and generated IDs from RunBatch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import psutil

from run import HERE, LAB, WEIGHTS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    src = HERE.parents[1] / "src"
    output = LAB / "batch-replay"
    output.mkdir(exist_ok=True)
    family = src / "Maomi.LLM.Runtime.Translation.QingYi"
    sources = {}
    for path in family.glob("*.cs"):
        code = path.read_text(encoding="utf-8-sig")
        sources[path.name] = digest(path)
        if path.name == "Search.cs":
            code = code.replace("private int _sourceLength,", "private int[] _inputIds = [];\n    private int _sourceLength,")
            code = code.replace("_sourceLength = source.Length;", "_sourceLength = source.Length;\n        _inputIds = source;")
            code = code.replace("_sourceLength, ids.Length, limit);", "_sourceLength, ids.Length, limit, _inputIds, ids.ToArray());")
        if path.name == "QingYiTranslationRuntime.cs":
            code = code.replace("int GeneratedTokenCount, bool ReachedTokenLimit);",
                                "int GeneratedTokenCount, bool ReachedTokenLimit, int[] InputIds, int[] OutputIds);")
        (output / path.name).write_text(code, encoding="utf8")
    shutil.copyfile(src / "ModelKernels/ParallelProjection.cs", output / "ParallelProjection.cs")
    sources["ParallelProjection.cs"] = digest(output / "ParallelProjection.cs")
    (output / "Replay.csproj").write_text(f"""<Project Sdk="Microsoft.NET.Sdk">
<PropertyGroup>
<OutputType>Exe</OutputType><TargetFramework>net11.0</TargetFramework>
<AllowUnsafeBlocks>true</AllowUnsafeBlocks><ImplicitUsings>enable</ImplicitUsings><Nullable>enable</Nullable>
</PropertyGroup>
<ItemGroup><ProjectReference Include="{src}/Maomi.LLM.Runtime/Maomi.LLM.Runtime.csproj"/></ItemGroup>
</Project>""", encoding="utf8")
    (output / "Program.cs").write_text("""using System.Text.Json;
using Maomi.LLM.Runtime.Models.Translation.QingYi;

using var engine = QingYiTranslationRuntime.Load(args[0]);
var json = new JsonSerializerOptions(JsonSerializerDefaults.Web);
var items = File.ReadLines(args[1]).Select(x => JsonSerializer.Deserialize<Input>(x, json)!).ToArray();
var outputs = new QingYiTranslationResult[items.Length];
Parallel.For(0, 4, i =>
{
    var texts = items.Where((_, j) => j % 4 == i).Select(x => x.Text).ToArray();
    var results = engine.RunBatch(texts, items[0].Source, items[0].Target);
    for (int j = 0; j < results.Count; j++) outputs[j * 4 + i] = results[j];
});
Console.WriteLine(JsonSerializer.Serialize(items.Select((x, i) => new { x.Id, Result = outputs[i] }), json));
record Input(string Id, string Source, string Target, string Text);
""", encoding="utf8")
    subprocess.run(["dotnet", "build", output, "-c", "Release", "-m:2", "-p:NuGetAudit=false",
                    "--artifacts-path", LAB / "batch-replay-build", "-v:q"], check=True)
    return LAB / "batch-replay-build/bin/Replay/release/Replay.dll", sources


def compare(binary, pair, split, sources):
    corpus = HERE / f"reference/data/{split}.{pair}.jsonl"
    measured = subprocess.check_output(["dotnet", binary, WEIGHTS["qingyi"], corpus],
                                       env=dict(os.environ, DOTNET_TieredCompilation="0"))
    records = json.loads(measured)
    baseline = HERE / (f"reference/acceptance/replay.devtest.{pair}.base.json" if split == "devtest"
                       else f"trace/{pair}.base.json")
    expected = {r["id"]: r["output"] for r in json.loads(baseline.read_bytes())["results"]}
    assert len(records) == len(expected) == len(set(r["id"] for r in records))
    for item in records:
        prev = expected[item["id"]]
        result = item["result"]
        assert (prev["sourceIds"], prev["ids"], prev["text"], prev["limit"]) == (
            result["inputIds"], result["outputIds"], result["text"], result["reachedTokenLimit"]), item["id"]
    report = dict(pair=pair, split=split, verified=len(records), baseline=digest(baseline),
                  assembly=digest(binary), source=sources, results=records)
    path = HERE / f"validation/pair-replay.{split}.{pair}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
    print(path.name, len(records), "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cores", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if {0, 2, 4, 6}.intersection(args.cores):
        raise ValueError("Reserve formal benchmark cores for timing")
    psutil.Process().cpu_affinity(args.cores)
    binary, hashes = build()
    for split in ("dev", "devtest"):
        for pair in ("en-zh", "zh-en"):
            compare(binary, pair, split, hashes)
