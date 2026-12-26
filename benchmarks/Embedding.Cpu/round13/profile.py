"""Single-session layer shares. Use --run --mask 10 (hex, CPU 4), omit --run to verify offline.

Percentages use elapsed ticks inside transformer layers only. Up includes folded
SiLU. Attention covers GQA.Run including packing. Other includes normalization,
bias, rotary embeddings, head transforms, residuals, control and timer overhead.
"""
import argparse
from base64 import b64decode
import csv
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = spec_from_file_location("round10_results", HERE.parent / "round10/results.py")
r10 = module_from_spec(spec)
spec.loader.exec_module(r10)

PACKAGE = "Maomi.LLM.Runtime.Embedding.JevEmbed"
LENGTHS = (128, 262, 386, 499)
STAGES = ("Q", "K", "V", "O", "gate", "up", "down", "attention", "other")
LAYERS = {"jevembed-kalm-mini": 24, "jevembed-qwen3-0.6b": 28}

# This class exists only in the temporary assembly. Buffer samples until the
# driver finishes timing. One worker and one scheduler slot own all counters.
TIMER = """
public static class LayerProfile
{
    private static readonly long[] Times = new long[8];
    private static readonly List<long[]> Samples = new(256);
    private static long start, phase;
    private static long Now => System.Diagnostics.Stopwatch.GetTimestamp();
    internal static void Begin() { Array.Clear(Times); start = Now; }
    internal static void Enter() => phase = Now;
    internal static void Leave(int i) => Times[i] += Now - phase;
    internal static void End(int tokens, int layer)
    {
        long total = Now - start;
        Samples.Add([tokens, layer, ..Times, total - Times.Sum()]);
    }
    public static void Reset() => Samples.Clear();
    public static void Save(string path) =>
        File.WriteAllLines(path, Samples.Select(row => string.Join(",", row)));
}
"""


def replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Unexpected source near {before}")
    return text.replace(before, after)


def prepare(tmp):
    src = ROOT / "src" / PACKAGE
    math = (src / "JevEmbedMath.cs").read_text(encoding="utf8")
    (tmp / "JevEmbedMath.cs").write_text(math + TIMER, encoding="utf8")
    model = (src / "JevEmbedModel.cs").read_text(encoding="utf8")
    for anchor, call in (("ct.ThrowIfCancellationRequested(); int b =", "Begin()"),
                         ("if (layer < s.Layers-1)", "End(ids.Length, layer)")):
        model = replace(model, anchor, f"LayerProfile.{call};\n            " + anchor)
    for i in range(8):
        pattern = rf"Linear\(b\+{i+2},[^;]+;" if i < 7 else r"_gqa\.Run\([^;]+;"
        model, count = re.subn(pattern, rf"LayerProfile.Enter(); \g<0> LayerProfile.Leave({i});", model)
        if count != (2 if i < 3 else 1):
            raise ValueError(STAGES[i])
    (tmp / "JevEmbedModel.cs").write_text(model, encoding="utf8")
    (tmp / "profile.targets").write_text(f"""<Project>
  <ItemGroup Condition="'$(MSBuildProjectName)' == '{PACKAGE}'">
    <Compile Remove="JevEmbedModel.cs;JevEmbedMath.cs" />
    <Compile Include="$(MSBuildThisFileDirectory)JevEmbedModel.cs;$(MSBuildThisFileDirectory)JevEmbedMath.cs" />
  </ItemGroup>
</Project>""", encoding="utf8")
    driver = HERE.parent / "round10/driver"
    app = tmp / "driver"
    app.mkdir()
    shutil.copyfile(driver / "Driver.csproj", app / "Driver.csproj")
    code = (driver / "Program.cs").read_text(encoding="utf8")
    for a, b in (("object gate = new();", "LayerProfile.Reset(); object gate = new();"),
                 ("model.Dispose();", 'LayerProfile.Save(dest + ".layers"); model.Dispose();')):
        code = replace(code, a, b)
    (app / "Program.cs").write_text(code, encoding="utf8")


def select(refs, model):
    rows = refs[model, "doc", 0]
    return [next(x for x in rows if int(x["tokens"]) == n) for n in LENGTHS]


def inputs(source, model, expected):
    lines = (source / f"{model}-doc-0.tsv").read_text(encoding="utf8").splitlines()
    warm = [line for line in lines if line.startswith("warm\t")]
    if len(warm) != 2:
        raise ValueError("Missing warmup rows")
    docs = dict(line.split("\t") for line in lines if line not in warm)
    for row in expected:
        key = row["key"]
        if sha256(b"1226:" + b64decode(docs[key], validate=True)).hexdigest() != key:
            raise ValueError(key)
        warm.append(key + "\t" + docs[key])
    return "\n".join(warm) + "\n"


def collect(args, refs, tmp):
    prepare(tmp)
    subprocess.run(["dotnet", "build", tmp / "driver/Driver.csproj", "-c", "Release", "-m:2",
                    "-p:NuGetAudit=false", "-p:UseSharedCompilation=false", f"-p:Tree={ROOT}",
                    f"-p:CustomAfterMicrosoftCommonTargets={tmp / 'profile.targets'}",
                    "--artifacts-path", tmp / "build", "-o", tmp / "app"], cwd=ROOT, check=True)
    env = dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="1")
    with ZipFile(tmp / "profile.zip", "x", compression=ZIP_DEFLATED) as z:
        z.writestr("mask.txt", args.mask)
        for model, (_, dim) in r10.REFERENCE.items():
            data = tmp / "docs.tsv"
            data.write_text(inputs(args.source, model, select(refs, model)), encoding="ascii")
            subprocess.run(["dotnet", tmp / "app/Driver.dll", model, args.models / model / "model.safetensors",
                            data, "1", "1", tmp / model, args.mask, "1"], check=True, env=env)
            blob = (tmp / (model + ".bin")).read_bytes()
            size = 4 * dim
            if len(blob) != size * len(LENGTHS):
                raise ValueError("Unexpected vector size")
            hashes = [sha256(blob[i:i + size]).hexdigest() for i in range(0, len(blob), size)]
            z.writestr(model + ".sha256", "\n".join(hashes) + "\n")
            for ext in (".csv", ".layers"):
                z.write(tmp / (model + ext), model + ext)


def summary(folder, refs):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["model", "tokens", "projectionPct", *(s + "Pct" for s in STAGES)])
    with ZipFile(folder / "profile.zip") as z:
        if z.testzip() or int(z.read("mask.txt"), 16).bit_count() != 1:
            raise ValueError("Invalid archive or affinity")
        for model, layers in LAYERS.items():
            field, dim = r10.REFERENCE[model]
            rows = r10.rows(z.read(model + ".csv"))
            hashes = z.read(model + ".sha256").decode().splitlines()
            records = list(csv.reader(z.read(model + ".layers").decode().splitlines()))
            if len(records) != layers * len(LENGTHS):
                raise ValueError("Missing or extra layers")
            totals = []
            for i, (row, ref, digest) in enumerate(zip(rows, select(refs, model), hashes, strict=True)):
                if (any(row[k] != ref[k] for k in ("key", "tokens", "dim")) or int(row["dim"]) != dim
                        or row["truncated"] != "False" or int(row["batch"]) != i or digest != ref[field]):
                    raise ValueError((model, i, "round 9 mismatch"))
                samples = []
                for j in range(layers):
                    n, layer, *ticks = map(int, records[i * layers + j])
                    if (n, layer) != (LENGTHS[i], j) or len(ticks) != len(STAGES) or min(ticks) <= 0:
                        raise ValueError((model, i, j))
                    samples.append(ticks)
                totals.append([sum(stage) for stage in zip(*samples)])
            aggregate = [sum(stage) for stage in zip(*totals)]
            for n, ticks in zip((*LENGTHS, "all"), [*totals, aggregate], strict=True):
                values = [sum(ticks[:7]), *ticks]
                writer.writerow([model, n, *(round(100 * v / sum(ticks), 2) for v in values)])
    return output.getvalue().encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--mask", default="10", help="single logical CPU in hex")
    parser.add_argument("--models", type=Path, default=Path("G:/embed-lab/models"))
    parser.add_argument("--source", type=Path, default=ROOT / "artifacts/r12/measure")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    refs = r10.reference()
    path = args.output / "profile.csv"
    if args.run:
        if not 0 < int(args.mask, 16) <= 0xffffffff or int(args.mask, 16).bit_count() != 1:
            parser.error("Choose a single logical CPU in a 32-bit mask")
        args.output.mkdir(parents=True, exist_ok=True)
        if path.exists() or (args.output / "profile.zip").exists():
            parser.error("Choose an empty output location")
        (ROOT / "artifacts").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "artifacts") as temp:
            tmp = Path(temp)
            collect(args, refs, tmp)
            table = summary(tmp, refs)
            shutil.copyfile(tmp / "profile.zip", args.output / "profile.zip")
            path.write_bytes(table)
    table = summary(args.output, refs)
    if path.read_bytes() != table:
        raise ValueError("Profile summary drift")
    print(table.decode(), end="")
