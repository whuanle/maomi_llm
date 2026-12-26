"""Instrument a disposable copy of the BERT package and run one CPU worker."""
import csv
import hashlib
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
import xml.etree.ElementTree as ET

out = Path(__file__).resolve().parent
repo = out.parents[2]
src = repo / "src"
bert = src / "Maomi.LLM.Runtime.Embedding.Bert"
lab = Path(os.environ.get("EMBED_LAB", "G:/embed-lab"))
mask = os.environ.get("PROFILE_CPU_MASK", "100")
artifacts = repo / "artifacts"
artifacts.mkdir(exist_ok=True)
work = Path(tempfile.mkdtemp(prefix="bert-probe-", dir=artifacts))
env = dict(os.environ, DOTNET_PROCESSOR_COUNT="1", DOTNET_TieredCompilation="0")


def replace(name, pairs):
    p = work / (name + ".cs")
    s = p.read_text(encoding="utf-8")
    for old, new in pairs:
        if s.count(old) != 1:
            raise ValueError(f"Instrumentation point changed in {p}: {old}")
        s = s.replace(old, new)
    p.write_text(s, encoding="utf-8")


def prepare():
    csproj = ET.parse(next(bert.glob("*.csproj")))
    files = [p for p in bert.rglob("*.cs") if not {"obj", "bin"}.intersection(p.parts)]
    files += [(bert / node.attrib["Include"]).resolve() for node in csproj.findall(".//Compile")]
    with (out / "sources.sha256").open("w", encoding="utf-8") as manifest:
        for f in sorted(files):
            dest = work / f.name
            if dest.exists():
                raise FileExistsError(f)
            shutil.copyfile(f, dest)
            digest = hashlib.sha256(f.read_bytes()).hexdigest()
            print(digest, f.relative_to(repo).as_posix(), file=manifest)
    (work / "Probe.csproj").write_text("""<Project Sdk="Microsoft.NET.Sdk">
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
    shutil.copyfile(out / "Program.cs.in", work / "Program.cs")
    replace("BertEmbeddingProgram", [
        ("string text = program.Render(input, cancellationToken);",
         """Probe.Enter = System.Diagnostics.Stopwatch.GetTimestamp();
            string text;
            using (Probe.Measure("prefix", 1, input.Length, 0))
                text = program.Render(input, cancellationToken);"""),
        ("int count = constants.Tokenizer.Encode(run.Input, ids, run.Program._options.RejectTruncation, out bool truncated, run.Ct);",
         """int count;
                    bool truncated;
                    using (Probe.Measure("tokenizer", 1, run.Input.Length, 0))
                        count = constants.Tokenizer.Encode(run.Input, ids, run.Program._options.RejectTruncation, out truncated, run.Ct);"""),
        ("var snapshot = new EmbeddingResult", """EmbeddingResult snapshot;
                    using (Probe.Measure("snapshot", 1, program.Definition.HiddenSize, 0))
                        snapshot = new EmbeddingResult""")])
    replace("BertWordPieceTokenizer", [
        ("var sorted = _sorted ??", """using var timing = Probe.Measure("lookup", 1, 0, 0);
        var sorted = _sorted ??""")])
    pairs = []
    for slot, stage, rows in [(4, "word_embedding", "n"), (2, "position", "length"), (3, "type", "n")]:
        anchor = f"Embedding({slot}, ids"
        pairs.append((anchor, f'using (Probe.Measure("{stage}", {rows}, Width, 0)) {anchor}'))
    for slot, stage, i, o in [(5, "K", "Width", "Width"), (7, "Q", "Width", "Width"),
                              (9, "V", "Width", "Width"), (3, "out", "Width", "Width"),
                              (11, "ffn_up", "Width", "Intermediate"), (15, "ffn_down", "Intermediate", "Width")]:
        anchor = f"Affine(tile, b + {slot},"
        pairs.append((anchor, f'using (Probe.Measure("{stage}", n, {i}, {o})) {anchor}'))
    pairs += [
        ("Heads(q[queryRange]", """using var timing = Probe.Measure("attention", queries, length, HeadWidth);
                Heads(q[queryRange]"""),
        ("double norm = 0;", """using var timing = Probe.Measure("pool", n, Width, 0);
        double norm = 0;"""),
        ("double denominator = Math.Max", """using var l2 = Probe.Measure("l2", 1, Width, 0);
        double denominator = Math.Max"""),
        ("if (s.Activate &&", """using var biasTiming = Probe.Measure(s.Activate ? "gelu_bias" : "bias", s.Rows, s.OutputWidth, 0);
            if (s.Activate &&"""),
        ("var profile = (BertEmbeddingProfile)context.Profile;", """using var timing = Probe.Measure("norm", rows, Width, 0);
        var profile = (BertEmbeddingProfile)context.Profile;""")]
    replace("BertModel", pairs)
    replace("BertWorkspace", [
        ("        if (fast)\n", """        using var timing = Probe.Measure("residual", 1, left.Length, 0);
        if (fast)
""")])
    replace("BertPackedAttention", [
        ("Normalize(row, scale);", 'using (Probe.Measure("softmax", 1, keys, 0)) Normalize(row, scale);')])
    replace("JevHeadAttention", [
        ("double max = double.NegativeInfinity, denominator = 0;", """var timing = Probe.Measure("softmax", 1, count, 0);
            double max = double.NegativeInfinity, denominator = 0;"""),
        ("var dst = output.Slice(i * D, D);", """timing.Dispose();
            var dst = output.Slice(i * D, D);""")])


def run():
    subprocess.run(["dotnet", "build", "-c", "Release", "-m:1", "-p:UseSharedCompilation=false"],
                   cwd=work, env=env, check=True)
    for path in ["original", "packed"]:
        subprocess.run(["dotnet", work / "bin/Release/net11.0/Probe.dll", lab, path,
                        mask, out / f"{path}.csv"], cwd=work, env=env, check=True)


def summarize():
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["adapter", "kind", "stage", "texts", "calls", "mean_us", "median_us",
                         "mean_thread_cycles", "mean_managed_B", "arena_B"])
        for path in ["original", "packed"]:
            with (out / f"{path}.csv").open(encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            for kind in ["query", "doc"]:
                subset = [r for r in rows if r["kind"] == kind]
                keys = sorted(set(r["id"] for r in subset))
                for stage in sorted(set(r["stage"] for r in subset)):
                    selected = [r for r in subset if r["stage"] == stage]
                    us = [sum(float(r["wall_us"]) for r in selected if r["id"] == key) for key in keys]
                    writer.writerow([path, kind, stage, len(keys), sum(int(r["calls"]) for r in selected),
                                     round(statistics.mean(us), 3), round(statistics.median(us), 3),
                                     round(sum(int(r["thread_cycles"]) for r in selected) / len(keys), 2),
                                     round(sum(int(r["managed_B"]) for r in selected) / len(keys), 2),
                                     subset[0]["arena_B"]])


if __name__ == "__main__":
    prepare()
    run()
    summarize()
    print("Temporary project", work)
