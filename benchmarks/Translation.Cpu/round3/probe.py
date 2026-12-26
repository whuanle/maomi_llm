"""Hash every final encoder and decoder vector in isolated diagnostic copies."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile

from series import BENCH, DATA, ROOT, LAB, MODELS, WEIGHTS
from run import exclusive

REPO = BENCH.parents[1]
PACKAGE = "Maomi.LLM.Runtime.Translation.M2M100"


def replace(path, old, new):
    text = path.read_text(encoding="utf8")
    if text.count(old) != 1:
        raise ValueError((path, old))
    path.write_text(text.replace(old, new), encoding="utf8")


def build(folder, version):
    for name in ("Directory.Build.props", "Directory.Build.targets"):
        shutil.copy(REPO / name, folder)
    for name in (PACKAGE, "Maomi.LLM.Runtime.Translation.Marian", "ModelKernels", "Maomi.LLM.Runtime",
                 "Maomi.LLM.Runtime.Translation"):
        shutil.copytree(REPO / "src" / name, folder / "src" / name, ignore=shutil.ignore_patterns("bin", "obj"))
    if version == "r3base":
        subprocess.run(["git", "apply", ROOT / "baseline.patch"], cwd=folder, check=True)
    package = folder / "src" / PACKAGE
    program = package / "M2M100TranslationProgram.cs"
    model = package / "M2M100Model.cs"
    replace(program, "private bool _pending;", """private bool _pending;
        private readonly string _key = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(
            System.Text.Encoding.UTF8.GetBytes(request.Source)));""")
    replace(program, "var ct = step.Token;", """var ct = step.Token;
            Probe.Key = _key;""")
    (package / "Probe.cs").write_text("""using System.Runtime.InteropServices;
using System.Security.Cryptography;
namespace Maomi.LLM.Runtime.Models.Translation.M2M100;
internal static class Probe
{
    [ThreadStatic] internal static string? Key;
    internal static void Trace(int step, ReadOnlySpan<float> vector) =>
        Console.WriteLine($"vector {Key} {step} {Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(vector)))}");
}
""", encoding="utf8")
    replace(model, 'Values("encoder-final", final);', 'Values("encoder-final", final); Probe.Trace(-1, final);')
    replace(model, "if (!project || vocabulary?", """Probe.Trace(cachedPosition!.Value, normalized);
        Console.WriteLine("group " + Probe.Key + " 1");
        if (!project || vocabulary?""")
    if version == "r3final":
        batch = package / "M2M100Model.Batch.cs"
        replace(batch, "row.Commit();", "Probe.Trace(position, row.Hidden); row.Commit();")
        replace(batch, "DecodeGroup(group);", """DecodeGroup(group);
                Console.WriteLine("group " + Probe.Key + " " + group.Length);""")
    binary = folder / "bin"
    shutil.copytree(LAB / version / "bin/Runner/release", binary)
    subprocess.run(["dotnet", "build", package, "-c", "Release", "-f", "net11.0",
                    "-p:NuGetAudit=false", "-v:q", "-o", folder / "compiled"], check=True, cwd=folder)
    shutil.copy(folder / "compiled" / (PACKAGE + ".dll"), binary)
    return binary / "Runner.dll"


def measure(runner, model, folder, samples):
    manifest = folder / "probe.jsonl"
    manifest.write_bytes(b"\n".join(samples) + b"\n")
    target = folder / (model + ".json")
    with exclusive():
        proc = subprocess.run(["dotnet", runner, model, WEIGHTS[model], manifest, DATA / "warmup.en-zh.jsonl",
                               target, "8", "8", "85", "1", "4"], check=True, capture_output=True,
                              env=dict(os.environ, DOTNET_TieredCompilation="0"))
    reports = json.loads(target.read_bytes())
    ids = {sha256(row["text"].encode()).hexdigest().upper(): row["id"] for row in map(json.loads, samples)}
    vectors = {identifier: {} for identifier in ids.values()}
    groups = Counter()
    for line in proc.stdout.decode("utf8").splitlines():
        if not line.startswith(("vector ", "group ")):
            continue
        kind, key, *values = line.split()
        if key not in ids:
            continue
        if kind == "group":
            groups[int(values[0])] += 1
        else:
            steps = vectors[ids[key]]
            position = int(values[0])
            if position in steps:
                raise ValueError("Repeated step")
            steps[position] = values[1]
    count = 0
    for row in reports["results"]:
        generated = row["output"]["generated"]
        if row["status"] != "ok" or sorted(vectors[row["id"]]) != list(range(-1, generated)):
            raise ValueError(row)
        count += generated
    if count != sum(size * n for size, n in groups.items()):
        raise ValueError(groups)
    hashes = {name: sha256("".join(steps[i] for i in sorted(steps)).encode()).hexdigest()
              for name, steps in vectors.items()}
    return dict(steps=count, groups=groups, assembly=reports["summary"]["assembly"], sha256=hashes)


if __name__ == "__main__":
    samples = (DATA / "tune.en-zh.jsonl").read_bytes().splitlines()
    random.Random(20261223).shuffle(samples)
    results = {model: {} for model in MODELS[1:]}
    for version in ("r3base", "r3final"):
        with tempfile.TemporaryDirectory(dir=LAB) as path:
            folder = Path(path)
            with exclusive():
                runner = build(folder, version)
            for model in results:
                results[model][version] = measure(runner, model, folder, samples)
                print(version, model, results[model][version]["groups"], flush=True)
    for reports in results.values():
        if reports["r3base"]["sha256"] != reports["r3final"]["sha256"]:
            raise ValueError("Encoder or decoder hidden state mismatch")
    (ROOT / "hidden.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf8")
