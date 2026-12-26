"""Profile decoder slices on an isolated .NET 11 source copy. Never use these builds for throughput.

One CSV row per generated token. waitMs sums elapsed time entering CpuScheduler.Execute
across all slices of that token. stepMs spans the first permit attempt to token publication
inside the model. decoderMs covers all decoder layers (including a single-row embedding,
excluding grouped embedding and K/V synchronization). vocabMs spans first tile admission
to last participant leaving before winner publication, or the direct projection for one row.
Shared wall intervals belong to every participating row. Count group IDs once for totals.
A wait can overlap another request's group computation. Width zero denotes a forced token.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import random
import shutil
from statistics import mean
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
BENCH = ROOT.parent
REPO = BENCH.parents[1]
sys.path.insert(0, str(BENCH))
from run import LAB, WEIGHTS, exclusive

MODELS = ("marian-f32", "small100", "m2m100")
DATA = BENCH / "reference/data"
RUNTIME = "Maomi.LLM.Runtime"
PACKAGE = RUNTIME + ".Translation."
COLUMNS = ("id", "position", "active", "slices", "stepMs", "waitMs",
           "decoderId", "decoderRows", "decoderMs", "vocabId", "vocabRows", "vocabMs")

# Each model operation owns one probe. An owner cannot start its next token until
# the decoder and vocabulary leaders have published this token's measurements.
PROBE = """using System.Collections.Concurrent;
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;

namespace Maomi.LLM.Runtime;
public sealed class RoundProbe(string text)
{
    public static long Now => Stopwatch.GetTimestamp();
    [ThreadStatic] public static long Attempt;
    [ThreadStatic] public static long Wait;
    [ThreadStatic] private static RoundProbe? _current;
    public static RoundProbe Current => _current!;
    private static int _nextGroup;
    private static readonly ConcurrentQueue<Sample> Samples = new();
    private readonly string _key = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(text)));
    private int _slices, _active, _position;
    private long _start, _waiting;
    private Interval _decoder, _vocabulary;
    public readonly record struct Interval(int Id, int Rows, long Ticks)
    {
        public static Interval End(long start, int rows) =>
            new(Interlocked.Increment(ref _nextGroup), rows, Now - start);
    }
    private readonly record struct Sample(string Key, int Position, int Active, int Slices,
        long Wall, long Waiting, Interval Decoder, Interval Vocabulary);

    static RoundProbe()
    {
        int full = 0;
        AppDomain.CurrentDomain.FirstChanceException += (_, e) =>
        {
            if (e.Exception is SemaphoreFullException) Interlocked.Increment(ref full);
        };
        AppDomain.CurrentDomain.ProcessExit += (_, _) =>
        {
            using var writer = new StreamWriter(Environment.GetEnvironmentVariable("MT_PROBE_LOG")!);
            writer.WriteLine(Stopwatch.Frequency);
            writer.WriteLine(full);
            foreach (var r in Samples)
                writer.WriteLine($"{r.Key} {r.Position} {r.Active} {r.Slices} {r.Wall} {r.Waiting} " +
                    $"{r.Decoder.Id} {r.Decoder.Rows} {r.Decoder.Ticks} " +
                    $"{r.Vocabulary.Id} {r.Vocabulary.Rows} {r.Vocabulary.Ticks}");
        };
    }

    public void Begin(int position)
    {
        _current = this;
        if (_slices++ == 0)
        {
            _start = Attempt;
            _position = position;
            _decoder = _vocabulary = default;
            _active = 0;
            _waiting = 0;
        }
        _waiting += Wait;
    }
    public void ObserveActive(int active)
    {
        if (_slices == 1) _active = active;
    }
    public void Decoder(Interval interval) => _decoder = interval;
    public void Vocabulary(Interval interval) => _vocabulary = interval;
    public void Finish()
    {
        Samples.Enqueue(new(_key, _position, _active, _slices, Now - _start, _waiting, _decoder, _vocabulary));
        _slices = 0;
    }
}
"""


def replace(path, old, new):
    source = path.read_text(encoding="utf8")
    if source.count(old) != 1:
        raise ValueError((path, old))
    path.write_text(source.replace(old, new), encoding="utf8")


def instrument(src):
    (src / RUNTIME / "RoundProbe.cs").write_text(PROBE, encoding="utf8")
    runtime = src / RUNTIME / "Inference/InferenceRuntime.Execution.cs"
    replace(runtime, "Budget.CpuScheduler.Execute(work, static (state, _) => ExecuteStep(state), work.Stop.Token);",
            """RoundProbe.Attempt = RoundProbe.Now;
                Budget.CpuScheduler.Execute(work, static (state, _) =>
                {
                    RoundProbe.Wait = RoundProbe.Now - RoundProbe.Attempt;
                    ExecuteStep(state);
                }, work.Stop.Token);""")
    decoder = src / "ModelKernels/DecoderBatch.cs"
    replace(decoder, "internal bool Submit()", """internal readonly RoundProbe Probe = RoundProbe.Current;
        internal bool Submit()""")
    vocab = src / "ModelKernels/VocabularyBatch.cs"
    replace(vocab, "internal int Rows {", """internal int Active => Volatile.Read(ref _active);
    private long _probeStart;
    internal int Rows {""")
    replace(vocab, "internal VocabularyBatch Owner => owner;",
            """internal readonly RoundProbe Probe = RoundProbe.Current;
        internal VocabularyBatch Owner => owner;""")
    replace(vocab, "Rows = _waiting.Count;", "_probeStart = RoundProbe.Now;\n                Rows = _waiting.Count;")
    replace(vocab, "_publishing = true;", """_publishing = true;
            var interval = RoundProbe.Interval.End(_probeStart, Rows);
            for (int i = 0; i < Rows; i++) _owners[i]!.Probe.Vocabulary(interval);""")
    for name in ("M2M100", "Marian"):
        package = src / (PACKAGE + name)
        program = package / (name + "TranslationProgram.cs")
        model = package / (name + "Model.cs")
        batch = package / (name + "Model.Batch.cs")
        marian = name == "Marian"
        source = "input" if marian else "request.Source"
        replace(program, "private DecoderBatch.Row? _row;",
                "private DecoderBatch.Row? _row;\n        private readonly RoundProbe _probe = new(" + source + ");")
        entry = "cancellationToken.ThrowIfCancellationRequested();"
        replace(program, entry, entry + "\n            if (_stage == Stage.Decoder) _probe.Begin(_generated.Count - 1);")
        owner = "operation." if marian else ""
        replace(program, "int next;", f"RoundProbe.Current.ObserveActive({owner}_vocabulary?.Owner.Active ?? 0);\n"
                + (" " * (24 if marian else 12)) + "int next;")
        add = owner + "_generated.Add(next);"
        replace(program, add, add + " RoundProbe.Current.Finish();")
        call = "DecodeGroup(group, hidden, work[hidden.Length..], ct);" if marian else "DecodeGroup(group);"
        replace(batch, call, """long probeStart = RoundProbe.Now;
                """ + call + """
                var interval = RoundProbe.Interval.End(probeStart, group.Length);
                foreach (var member in group) member!.Probe.Decoder(interval);""")
        start = "Embed(id, 112, position, hidden, ct);" if marian else "Embed(ids, cachedPosition ?? 0, hidden);"
        stop = 'if (position == 0) trace?.Values("decoder-first-hidden", hidden);' if marian else (
            'if (cachedPosition == 0) Values("decoder-first-hidden", normalized);')
        replace(model, start, "long probeStart = RoundProbe.Now;\n        " + start)
        replace(model, stop, "RoundProbe.Current.Decoder(RoundProbe.Interval.End(probeStart, 1));\n        " + stop)
        if marian:
            direct = [(model, "Affine(14, 13, hidden, logits, 1, 512, 65001, ct);")]
        else:
            direct = [(model, "Multiply(weights.Shared, normalized[^HiddenSize..], logits, 1);"),
                      (batch, "Multiply(weights.Shared, row.Hidden, buffers.Logits, 1);")]
        for path, line in direct:
            replace(path, line, "long projectionStart = RoundProbe.Now;\n        " + line +
                    "\n        RoundProbe.Current.Vocabulary(RoundProbe.Interval.End(projectionStart, 1));")


def build(folder, version):
    for name in ("Directory.Build.props", "Directory.Build.targets"):
        shutil.copy(REPO / name, folder)
    src = folder / "src"
    modules = ("ModelKernels", PACKAGE + "Marian", PACKAGE + "M2M100")
    for name in (*modules, RUNTIME, RUNTIME + ".Translation"):
        shutil.copytree(REPO / "src" / name, src / name, ignore=shutil.ignore_patterns("bin", "obj"))
    if version in ("r4final", "r5oldpool"):
        subprocess.run(["git", "apply", "--include=src/*", ROOT / "baseline.patch"], cwd=folder, check=True)
    instrument(src)
    binary = folder / "bin"
    runner = "r5final" if version == "r5oldpool" else version
    shutil.copytree(LAB / runner / "bin/Runner/release", binary)
    for name in modules[1:]:
        subprocess.run(["dotnet", "build", src / name, "-c", "Release", "-f", "net11.0",
                        "-p:NuGetAudit=false", "-v:q", "-o", folder / "compiled"], check=True, cwd=folder)
    for name in (*modules[1:], RUNTIME):
        shutil.copy(folder / "compiled" / (name + ".dll"), binary)
    return binary / "Runner.dll"


def summarize(rows):
    def describe(group):
        def widths(prefix):
            return dict(sorted(Counter(r[prefix + "Rows"] for r in group).items()))
        return dict(tokens=len(group), decoderRows=widths("decoder"), vocabRows=widths("vocab"),
                    p95StepMs=sorted(r["stepMs"] for r in group)[ceil(.95 * len(group)) - 1],
                    means={field: round(mean(r[field] for r in group), 5)
                           for field in ("slices", "stepMs", "waitMs", "decoderMs", "vocabMs")})

    summary = {"all": describe(rows)}
    for label, subset in (("position0to15", [r for r in rows if r["position"] < 16]),
                          ("position16to31", [r for r in rows if 16 <= r["position"] < 32]),
                          ("position32plus", [r for r in rows if r["position"] >= 32]),
                          ("active1to4", [r for r in rows if 1 <= r["active"] <= 4]),
                          ("active5plus", [r for r in rows if r["active"] > 4])):
        if subset:
            summary[label] = describe(subset)
    for phase in ("decoder", "vocab"):
        groups = {}
        for row in rows:
            width = row[phase + "Rows"]
            if not width:
                continue
            groups.setdefault(row[phase + "Id"], []).append((width, row[phase + "Ms"]))
        if any(len(set(group)) != 1 or len(group) != group[0][0] for group in groups.values()):
            raise ValueError(f"Group membership mismatch for {phase}")
        summary[phase + "Groups"] = dict(sorted(Counter(g[0][0] for g in groups.values()).items()))
    return summary


def measure(folder, runner, model, version, samples, mask):
    manifest = folder / "probe.jsonl"
    manifest.write_bytes(b"\n".join(samples) + b"\n")
    log = folder / (model + ".log")
    target = folder / (model + ".json")
    with exclusive():
        subprocess.run(["dotnet", runner, model.split("-")[0], WEIGHTS[model], manifest,
                        DATA / "warmup.en-zh.jsonl", target, "8", "8", str(mask), "1", "4",
                        "default" if version == "r4final" else "pool"],
                       check=True, stdout=subprocess.DEVNULL,
                       env=dict(os.environ, DOTNET_TieredCompilation="0", MT_PROBE_LOG=str(log)))
    report = json.loads(target.read_bytes())
    ids = {sha256(row["text"].encode()).hexdigest().upper(): row["id"] for row in map(json.loads, samples)}
    if len(samples) != 40 or len(ids) != 40 or report["summary"]["adapter"] != "BatchedAdapter":
        raise ValueError("Expected 40 distinct requests via BatchedAdapter")
    # A verified fourth-round report is the fixed ID and output reference for both builds.
    base = BENCH / "round4/gates" / f"{model}.en-zh.tune40.b1.c8.w8.r0.r3final.json"
    expected = json.loads(base.read_bytes())["results"]
    results = report["results"]
    if (len(results) != 40 or any(a["status"] != "ok" or a["id"] != b["id"] or a["output"] != b["output"]
                                  for a, b in zip(results, expected))):
        raise ValueError((version, model, "Generated outputs differ"))
    lines = log.read_text(encoding="utf8").splitlines()
    frequency = int(lines[0])
    index = {}
    for line in lines[2:]:
        key, *values = line.split()
        if key not in ids:
            continue  # Exclude all warm-up requests.
        row = dict(zip(COLUMNS, [ids[key], *map(int, values)], strict=True))
        for field in COLUMNS:
            if field.endswith("Ms"):
                row[field] = round(1000 * row[field] / frequency, 6)
        position = (row["id"], row["position"])
        forced = model == "m2m100" and row["position"] == 0
        if (position in index or row["decoderRows"] <= 0 or (row["vocabRows"] == 0) != forced
                or row["waitMs"] > row["stepMs"] or row["slices"] < 1):
            raise ValueError(row)
        index[position] = row
    rows = [index.pop((r["id"], i)) for r in results for i in range(r["output"]["generated"])]
    if index:
        raise ValueError("Unexpected extra steps")
    summary = summarize(rows)
    summary["assembly"] = report["summary"]["assembly"]
    summary["affinity"] = mask
    summary["semaphoreFullExceptionsIncludingWarmup"] = int(lines[1])
    prefix = ROOT / "probe" / f"{model}.{version}"
    prefix.parent.mkdir(exist_ok=True)
    with Path(str(prefix) + ".csv").open("w", encoding="utf8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    Path(str(prefix) + ".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(version, model, summary["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("versions", nargs="*", default=["r4final", "r5oldpool", "r5final"])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--mask", type=int, default=85)
    parser.add_argument("--verify", action="store_true", help="Recompute summaries from existing CSV files")
    args = parser.parse_args()
    samples = (DATA / "tune.en-zh.jsonl").read_bytes().splitlines()
    random.Random(20261223).shuffle(samples)
    for version in args.versions:
        if args.verify:
            for model in args.models:
                prefix = ROOT / "probe" / f"{model}.{version}"
                with Path(str(prefix) + ".csv").open(encoding="utf8") as stream:
                    rows = [{k: v if k == "id" else float(v) if k.endswith("Ms") else int(v)
                             for k, v in row.items()} for row in csv.DictReader(stream)]
                summary = json.loads(Path(str(prefix) + ".json").read_bytes())
                summary.pop("assembly")
                summary.pop("affinity", None)
                summary.pop("semaphoreFullExceptionsIncludingWarmup", None)
                if json.loads(json.dumps(summarize(rows))) != summary:
                    raise ValueError(prefix)
                print(version, model, len(rows), "verified")
            continue
        with tempfile.TemporaryDirectory(dir=LAB) as path:
            folder = Path(path)
            with exclusive():
                runner = build(folder, version)
            for model in args.models:
                measure(folder, runner, model, version, samples, args.mask)
