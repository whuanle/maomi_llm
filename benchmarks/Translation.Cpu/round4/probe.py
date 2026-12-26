"""Verify Marian F32 hidden states and count decoder group sizes outside timed builds."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
BENCH = ROOT.parent
REPO = BENCH.parents[1]
DATA = BENCH / "reference/data"
PACKAGE = "Maomi.LLM.Runtime.Translation.Marian"
sys.path.insert(0, str(BENCH))
from run import LAB, WEIGHTS, exclusive


def replace(path, old, new):
    source = path.read_text(encoding="utf8")
    if source.count(old) != 1:
        raise ValueError((path, old))
    path.write_text(source.replace(old, new), encoding="utf8")


def instrument(package, version):
    program = package / "MarianTranslationProgram.cs"
    model = package / "MarianModel.cs"
    # The executing thread may change at every yield. Trace the completed row on its
    # owner's step, even when another request performed the grouped matrix work.
    replace(program, "private bool _awaitingToken;", """private bool _awaitingToken;
        private readonly string _key = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(
            System.Text.Encoding.UTF8.GetBytes(input)));""")
    replace(program, "cancellationToken.ThrowIfCancellationRequested();", """cancellationToken.ThrowIfCancellationRequested();
            Probe.Key = _key;""")
    (package / "Probe.cs").write_text("""using System.Runtime.InteropServices;
using System.Security.Cryptography;
namespace Maomi.LLM.Runtime.Models.Translation.Marian;
internal static class Probe
{
    [ThreadStatic] internal static string? Key;
    internal static void Trace(int step, ReadOnlySpan<float> vector) =>
        Console.WriteLine($"vector {Key} {step} {Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(vector)))}");
    internal static void Group(int size) => Console.WriteLine($"group {Key} {size}");
}
""", encoding="utf8")
    encoder = 'trace?.Values("encoder-final", hidden);'
    replace(model, encoder, encoder + " Probe.Trace(-1, hidden);")
    single = 'if (position == 0) trace?.Values("decoder-first-hidden", hidden);'
    replace(model, single, single + " Probe.Group(1);")
    submit = "if (vocabulary?.TrySubmit(hidden) == true)"
    replace(model, submit, "Probe.Trace(position, hidden);\n        " + submit)
    if version == "r4final":
        group = "DecodeGroup(group, hidden, work[hidden.Length..], ct);"
        replace(package / "MarianModel.Batch.cs", group, group + " Probe.Group(group.Length);")


def build(folder, version):
    for name in ("Directory.Build.props", "Directory.Build.targets"):
        shutil.copy(REPO / name, folder)
    for name in (PACKAGE, "ModelKernels", "Maomi.LLM.Runtime", "Maomi.LLM.Runtime.Translation",
                 "Maomi.LLM.Runtime.Translation.M2M100"):
        shutil.copytree(REPO / "src" / name, folder / "src" / name, ignore=shutil.ignore_patterns("bin", "obj"))
    if version == "r3final":
        subprocess.run(["git", "apply", "--include=src/*", ROOT / "baseline.patch"], cwd=folder, check=True)
    package = folder / "src" / PACKAGE
    instrument(package, version)
    binary = folder / "bin"
    shutil.copytree(LAB / version / "bin/Runner/release", binary)
    subprocess.run(["dotnet", "build", package, "-c", "Release", "-f", "net11.0",
                    "-p:NuGetAudit=false", "-v:q", "-o", folder / "compiled"], check=True, cwd=folder)
    shutil.copy(folder / "compiled" / (PACKAGE + ".dll"), binary)
    return binary / "Runner.dll"


def measure(runner, folder, samples):
    manifest = folder / "probe.jsonl"
    manifest.write_bytes(b"\n".join(samples) + b"\n")
    target = folder / "report.json"
    with exclusive():
        proc = subprocess.run(["dotnet", runner, "marian", WEIGHTS["marian-f32"], manifest,
                               DATA / "warmup.en-zh.jsonl", target, "8", "8", "85", "1", "4"],
                              check=True, stdout=subprocess.PIPE, env=dict(os.environ, DOTNET_TieredCompilation="0"))
    report = json.loads(target.read_bytes())
    ids = {sha256(row["text"].encode()).hexdigest().upper(): row["id"] for row in map(json.loads, samples)}
    vectors = {identifier: {} for identifier in ids.values()}
    if len(samples) != 40 or len(vectors) != 40 or report["summary"]["adapter"] != "BatchedAdapter":
        raise ValueError("Expected 40 distinct Marian BatchedAdapter requests")
    groups = Counter()
    for line in proc.stdout.decode("utf8").splitlines():
        if not line.startswith(("vector ", "group ")):
            continue
        kind, key, *values = line.split()
        if key not in ids:
            continue  # Separate warm-up set.
        if kind == "group":
            groups[int(values[0])] += 1
        else:
            steps = vectors[ids[key]]
            position = int(values[0])
            if position in steps:
                raise ValueError((ids[key], position, "Repeated step"))
            steps[position] = values[1]
    count = 0
    outputs = {}
    for row in report["results"]:
        identifier = row["id"]
        if row["status"] != "ok" or identifier in outputs:
            raise ValueError(row)
        outputs[identifier] = row["output"]
        generated = row["output"]["generated"]
        if sorted(vectors[identifier]) != list(range(-1, generated)):
            raise ValueError((identifier, "Missing or extra vector"))
        count += generated
    if outputs.keys() != vectors.keys() or count != sum(size * n for size, n in groups.items()):
        raise ValueError(groups)
    hashes = {name: sha256("".join(steps[i] for i in sorted(steps)).encode()).hexdigest()
              for name, steps in vectors.items()}
    return dict(steps=count, groups=groups, assembly=report["summary"]["assembly"], sha256=hashes), outputs


if __name__ == "__main__":
    samples = (DATA / "tune.en-zh.jsonl").read_bytes().splitlines()
    random.Random(20261223).shuffle(samples)
    results = {}
    outputs = {}
    for version in ("r3final", "r4final"):
        with tempfile.TemporaryDirectory(dir=LAB) as path:
            folder = Path(path)
            with exclusive():
                runner = build(folder, version)
            results[version], outputs[version] = measure(runner, folder, samples)
            print(version, results[version]["groups"], flush=True)
    if outputs["r3final"] != outputs["r4final"] or results["r3final"]["sha256"] != results["r4final"]["sha256"]:
        raise ValueError("Marian output or hidden state mismatch")
    if set(results["r3final"]["groups"]) != {1} or max(results["r4final"]["groups"]) < 2:
        raise ValueError("Expected single-row baseline and grouped fourth-round decoding")
    (ROOT / "hidden.json").write_text(json.dumps({"marian": results}, indent=2, sort_keys=True) + "\n", encoding="utf8")
