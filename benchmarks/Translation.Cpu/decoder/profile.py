"""Build a separate, instrumented decoder. Never modifies production source."""
import argparse
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FAMILIES = {"Plamo": "plamo-3-translate-0.8b", "Hunyuan": "hy-mt3-1.8b", "IndexTranslate": "index-translate-2b"}
TIMER = r'''
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Maomi.LLM.Runtime.Models.Translation;

internal readonly struct StageTimer(string stage) : IDisposable
{
    private readonly long _start = Stopwatch.GetTimestamp();
    private readonly long _allocated = GC.GetAllocatedBytesForCurrentThread();
    private static readonly Dictionary<string, (long Ticks, long Bytes, int Count)> Totals = new();
    private static readonly List<string> Logits = new();
    private static int _request;

    internal static void Start() => _request++;

    public void Dispose()
    {
        var old = Totals.GetValueOrDefault(stage);
        Totals[stage] = (old.Ticks + Stopwatch.GetTimestamp() - _start,
            old.Bytes + GC.GetAllocatedBytesForCurrentThread() - _allocated, old.Count + 1);
    }

    internal static string Digest(ReadOnlySpan<float> values) =>
        Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(values)));

    internal static void Record(string digest)
    {
        Logits.Add(digest);
        var path = Environment.GetEnvironmentVariable("DECODER_PROFILE")!;
        using var writer = new StreamWriter(path, true);
        foreach (var (name, sample) in Totals.OrderBy(x => x.Key))
            writer.WriteLine(FormattableString.Invariant(
                $"{_request},{Logits.Count},{name},{sample.Count},{sample.Ticks * 1000.0 / Stopwatch.Frequency:F5},{sample.Bytes},{Logits[^1]}"));
        Totals.Clear();
        if (Logits.Count == 3) Logits.Clear();
    }
}
'''


def instrument(path, method, name, *, extra=""):
    text = path.read_text(encoding="utf-8-sig")
    signature = rf"((?:private|internal) (?:static )?\w+ {method}\([^)]*\)\s*\{{)"
    replacement = rf'\1{extra} using var timer = new StageTimer({name});'
    text, count = re.subn(signature, replacement, text)
    if count != 1:
        raise RuntimeError(f"{path}: {method} had {count} matches")
    path.write_text(text, encoding="utf-8")


FIXED = r'''
    private static readonly string Folder = Environment.GetEnvironmentVariable("DECODER_FIXED_PREFIX")!;
    private static readonly int[][] Prefixes = File.ReadAllLines(Path.Combine(Folder, "prefixes.csv"))
        .Select(line => line.Split(',').Select(int.Parse).ToArray()).ToArray();

    internal static void Capture(string phase, ReadOnlySpan<float> values)
    {
        string filename = $"{_request}.{Logits.Count + 1}.{phase}.f32";
        using var file = File.Create(Path.Combine(Folder, filename));
        file.Write(MemoryMarshal.AsBytes(values));
    }

    internal static int Feed(int selected, int cached)
    {
        File.AppendAllText(Path.Combine(Folder, "selected.csv"),
            $"{_request},{Logits.Count + 1},{selected},{cached}\n");
        var prefix = Prefixes[_request - 1];
        return Logits.Count < prefix.Length ? prefix[Logits.Count] : selected;
    }
'''


def capture_cache(family):
    layers, width = {"Plamo": (16, 128), "Hunyuan": (32, 512), "IndexTranslate": (6, 512)}[family]
    capture = f"""var cache = step.Context.Cache;
            Span<float> buffer = new float[cache.ValidTokenCount * {width}];
            for (int layer = 0; layer < {layers}; layer++)
            {{
                cache.ReadKeys(layer, 0, MemoryMarshal.AsBytes(buffer));
                StageTimer.Capture($"keys.{{layer}}", buffer);
                cache.ReadValues(layer, 0, MemoryMarshal.AsBytes(buffer));
                StageTimer.Capture($"values.{{layer}}", buffer);
            }}
            """
    if family == "IndexTranslate":
        capture += """for (int layer = 0; layer < 18; layer++)
            {
                StageTimer.Capture($"conv.{layer}", _linear.Conv(layer));
                StageTimer.Capture($"recurrent.{layer}", _linear.Recurrent(layer));
            }
            """
    return capture


def build(target, revision, fixed=False):
    target.mkdir(parents=True, exist_ok=False)
    dirs = ["src/Maomi.LLM.Runtime", "src/ModelKernels", "src/Maomi.LLM.Runtime.Translation"]
    dirs += [f"src/Maomi.LLM.Runtime.Translation.{family}" for family in FAMILIES]
    files = ["Directory.Build.props", "Directory.Build.targets", "global.json"]
    if revision:
        data = subprocess.check_output(["git", "-c", "core.autocrlf=false", "archive", "--format=zip",
                                        revision, *files, *dirs], cwd=ROOT)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            archive.extractall(target)
    else:
        for name in files:
            shutil.copy2(ROOT / name, target / name)
        for name in dirs:
            shutil.copytree(ROOT / name, target / name, ignore=shutil.ignore_patterns("bin", "obj"))
    shared = target / dirs[2]
    instrument(shared / "Bf16ParallelProjection.cs", "TryFeedForward", '"gate-up"')
    for family in FAMILIES:
        package = target / f"src/Maomi.LLM.Runtime.Translation.{family}"
        timer = TIMER.replace("    internal static void Start()", FIXED + "    internal static void Start()") if fixed else TIMER
        (package / "StageTimer.cs").write_text(timer, encoding="utf-8")
        projections = package / f"{family}Projections.cs"
        instrument(projections, "Project", 'output.Length / rows > 100000 ? "vocabulary" : input.Length / rows == 6144 ? "down" : "other-projection"')
        instrument(projections, "Normalize", '"normalize"')
        network = package / f"{family}Model.cs"
        instrument(network, "Forward", '"forward"')
        instrument(network, "Attend", '"full-attention"')
        if family == "IndexTranslate":
            instrument(package / "IndexTranslateLinear.cs", "Chunk", '"linear-chunk"')
            instrument(package / "IndexTranslateLinear.cs", "Recurrent", '"linear-recurrent"')
        tokenizer = package / (family + ("Prompt.cs" if family == "IndexTranslate" else "Tokenizer.cs"))
        instrument(tokenizer, "EncodeInput" if family == "Hunyuan" else "Prepare", '"encode"', extra=" StageTimer.Start();")
        program = package / f"{family}TranslationProgram.cs"
        instrument(program, "Select", '"select"', extra="" if fixed else " var digest = StageTimer.Digest(logits);")
        select = program.read_text(encoding="utf-8").replace("using var timer = ", "var timer = ")
        if fixed:
            select = select.replace("return best;", "timer.Dispose(); return best;")
            select, count = re.subn(r"(int next = Select\(buffers.Logits, [^;]+;)", capture_cache(family) + r"""StageTimer.Capture("raw", buffers.Logits);
            var digest = StageTimer.Digest(buffers.Logits);
            \1
            StageTimer.Capture("scores", buffers.Logits);
            next = StageTimer.Feed(next, step.Context.Cache.ValidTokenCount);
            StageTimer.Record(digest);""", select)
            if count != 1:
                raise RuntimeError("Missing selection site: " + family)
        else:
            select = select.replace("return best;", "timer.Dispose(); StageTimer.Record(digest); return best;")
        program.write_text(select, encoding="utf-8")
    bench = target / HERE.relative_to(ROOT)
    bench.mkdir(parents=True)
    shutil.copy2(HERE / "Decoder.csproj", bench)
    shutil.copy2(HERE / "QueuedBatch.cs", bench)
    driver = (HERE / "Program.cs").read_text(encoding="utf-8")
    for name in FAMILIES:
        driver = driver.replace(f"Create{name}TranslationSession(model)", f"Create{name}TranslationSession(model, new() {{ MaxNewTokens = 3 }})")
    (bench / "Program.cs").write_text(driver, encoding="utf-8")
    subprocess.run(["dotnet", "build", str(bench / "Decoder.csproj"), "-c", "Release",
                    "--artifacts-path", str(target / "artifacts"), "-p:NuGetAudit=false", "-v:q",
                    "-o", str(target / "driver")], cwd=target, check=True)


def run(target, models, mask, fixed=False):
    import os
    samples = [json.loads(line) for line in (HERE.parent / "reference/data/tune.en-zh.jsonl").read_text(encoding="utf-8").splitlines()]
    ordered = sorted(samples, key=lambda s: s["refTokens"])
    corpus = target / "profile.jsonl"
    corpus.write_text("".join(json.dumps([item["text"]]) + "\n" for item in [ordered[0], ordered[-1]]), encoding="utf-8")
    for name, folder in FAMILIES.items():
        csv = target / (name + ".csv")
        csv.write_text("request,step,stage,calls,ms,threadBytes,logitSha256\n", encoding="utf-8")
        env = dict(os.environ, DECODER_PROFILE=str(csv), TRANSLATION_CPU_MASK=str(mask))
        if fixed:
            captures = target / name
            captures.mkdir()
            env["DECODER_FIXED_PREFIX"] = str(captures)
            recorded = HERE / "results/profile-v1" / (name + ".jsonl")
            requests = [json.loads(line)["outputs"][0] for line in recorded.read_bytes().splitlines()[1:]]
            prefixes = [r["Ids"][r["Prompt"]:r["Prompt"] + 2] for r in requests]
            (captures / "prefixes.csv").write_text("".join(f"{a},{b}\n" for a, b in prefixes), encoding="utf8")
        with (target / (name + ".jsonl")).open("w", encoding="utf-8") as result:
            subprocess.run(["dotnet", str(target / "driver/Decoder.dll"), name, str(models / folder / "model.safetensors"),
                            "2", "1", str(corpus)], env=env,
                           stdout=result, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--revision", help="Use a Git revision for the baseline, working tree by default.")
    parser.add_argument("--models", type=Path, help="Run the diagnostic after building.")
    parser.add_argument("--mask", type=int, default=196608)
    parser.add_argument("--fixed", action="store_true", help="Replay the archived baseline prefix and export logits and scores.")
    args = parser.parse_args()
    build(args.directory.resolve(), args.revision, args.fixed)
    if args.models:
        run(args.directory.resolve(), args.models.resolve(), args.mask, args.fixed)
