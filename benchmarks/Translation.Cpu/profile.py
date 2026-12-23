"""Create an isolated diagnostic project. Production binaries have no stage timers."""
import argparse
from pathlib import Path
import subprocess

p = argparse.ArgumentParser()
p.add_argument("tree", type=Path)
p.add_argument("output", type=Path)
p.add_argument("--resources", action="store_true", help="Collect Windows thread cycles and allocation counters")
args = p.parse_args()
src = args.tree.resolve() / "src"
out = args.output.resolve()
out.mkdir(exist_ok=True, parents=True)
(out / "Profile.csproj").write_text(f"""<Project Sdk="Microsoft.NET.Sdk">
<PropertyGroup>
<OutputType>Exe</OutputType><TargetFramework>net11.0</TargetFramework>
<AllowUnsafeBlocks>true</AllowUnsafeBlocks><ImplicitUsings>enable</ImplicitUsings><Nullable>enable</Nullable>
</PropertyGroup>
<ItemGroup><ProjectReference Include="{src}/Maomi.LLM.Runtime/Maomi.LLM.Runtime.csproj"/></ItemGroup>
</Project>""", encoding="utf8")
family = src / "Maomi.LLM.Runtime.Translation.QingYi"
if (family / "Linear.Workers.cs").exists():
    (out / "ParallelProjection.cs").write_bytes((src / "ModelKernels/ParallelProjection.cs").read_bytes())
for path in family.glob("*.cs"):
    code = path.read_text(encoding="utf-8-sig")
    if path.name == "Search.cs":
        code = code.replace("_model.Encode(source, ct);", """Profile.Source = source;
        long start = Profile.Now;
        _model.Encode(source, ct);
        Profile.Add("encode", start);""")
        if "private QingYiTranslationResult? Advance" in code:
            code = code.replace("_model.Step(", "Profile.DecodeStart = Profile.Now;\n            _model.Step(")
            code = code.replace("int step = _step++;", "int step = _step++; long start = Profile.DecodeStart;")
        else:
            code = code.replace("_model.Step(", "start = Profile.Now;\n            _model.Step(")
        code = code.replace("top.Fill(", """Profile.Add(step == 0 ? "first" : "decode", start);
            start = Profile.Now;
            top.Fill(""")
        code = code.replace("int count = 0;", """Profile.Add("search", start);
            int count = 0;""")
        code = code.replace("new(weights.Tokenizer.Decode(ids),", "new(Profile.Decode(weights.Tokenizer, ids),")
    if path.name == "Transformer.cs":
        for call in ("weights.Embedding.Project(_norm, logits, n, ct);", "Project(weights.Embedding, _norm, logits, n, ct);"):
            code = code.replace(call, 'long start = Profile.Now;\n        ' + call + '\n        Profile.Add("vocab", start);')
    if path.name == "Linear.cs":
        code = code.replace("if (width % 64", """using var measure = new Profile.ProjectTimer(rows, scales.Length, width);
        if (width % 64""")
    if args.resources:
        code = code.replace("long start = Profile.", "var start = Profile.")
        if path.name == "Tokenizer.cs":
            signature = "internal int[] Encode(string text, bool toChinese, CancellationToken ct)\n    {"
            assert code.count(signature) == 1
            code = code.replace(signature, signature + '\n        using var timer = new Profile.Timer("tokenize");')
    (out / path.name).write_text(code, encoding="utf8")
(out / "Program.cs").write_text("""using System.Diagnostics;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Translation.QingYi;

using var process = Process.GetCurrentProcess();
if (OperatingSystem.IsWindows() || OperatingSystem.IsLinux()) process.ProcessorAffinity = int.Parse(args[2]);
using var engine = QingYiTranslationRuntime.LoadWithBudget(args[0], new(256L << 20, 1, 1));
engine.Translate("Good morning, everyone.", "en", "zh");
foreach (var line in File.ReadLines(args[1]))
{
    var data = JsonDocument.Parse(line).RootElement;
    string Get(string key) => data.GetProperty(key).GetString()!;
    Profile.Times.Clear();
    Profile.Bytes = 0;
    var start = Profile.Now;
    var result = engine.Run(Get("text"), Get("source"), Get("target"));
    Profile.Add("total", start);
    Console.WriteLine(JsonSerializer.Serialize(new { id = Get("id"), result, Profile.Source, Profile.Ids,
        Profile.Bytes, ms = Profile.Times.ToDictionary(x => x.Key, x => x.Value * 1000.0 / Stopwatch.Frequency) }));
}
static class Profile
{
    public static long Now => Stopwatch.GetTimestamp();
    public static Dictionary<string, long> Times = new();
    public static long Bytes, DecodeStart;
    public static int[] Source = [], Ids = [];
    public static void Add(string name, long start) => Times[name] = Times.GetValueOrDefault(name) + Now - start;
    public static string Decode(Tokenizer tokenizer, ReadOnlySpan<int> tokens)
    {
        Ids = tokens.ToArray();
        var start = Now;
        string text = tokenizer.Decode(tokens);
        Add("detokenize", start);
        return text;
    }
    public readonly struct ProjectTimer(int rows, int cols, int width) : IDisposable
    {
        private readonly long _start = Now;
        public void Dispose()
        {
            Add("project", _start);
            Bytes += (long)width * cols * ((rows + 3) / 4);
        }
    }
}
""", encoding="utf8")
if args.resources:
    (out / "Program.cs").write_bytes(Path(__file__).with_name("ProfileCounters.cs").read_bytes())
subprocess.run(["dotnet", "build", out / "Profile.csproj", "-c", "Release", "-p:NuGetAudit=false",
                "--artifacts-path", out / "build", "-v:q"], check=True)
