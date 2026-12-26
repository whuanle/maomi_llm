"""Profile the frozen INT8 path using the round 13 single-thread temporary build."""
from pathlib import Path
import argparse
import sys
import tempfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from round13 import profile as stages
from round16 import compare as r16

original = stages.prepare


def prepare(tmp):
    original(tmp)
    project = tmp / "driver/Driver.csproj"
    project.write_text(project.read_text().replace("<PropertyGroup>",
        "<PropertyGroup><DefineConstants>JEV_BENCH_INT8</DefineConstants>"))
    # The paired gate call includes quantization and both products.
    model = tmp / "JevEmbedModel.cs"
    text = model.read_text()
    for name, i in (("gateWeights", 4), ("downWeights", 6)):
        start = text.index("_int8.Project(" + name)
        end = text.index(";", start) + 1
        text = text[:start] + "LayerProfile.Enter(); " + text[start:end] + f" LayerProfile.Leave({i});" + text[end:]
    model.write_text(text)


def report(directory):
    refs, hashes = r16.reference()
    with ZipFile(directory / "profile.zip") as z:
        if z.testzip() or z.read("mask.txt") != b"10":
            raise ValueError("Bad archive")
        for model, layers in stages.LAYERS.items():
            selected = stages.select(refs, model)
            rows = stages.r10.rows(z.read(model + ".csv"))
            gold = hashes[stages.r10.prefix("new", model, "doc", 1, 0)]
            for x, row, digest in zip(selected, rows, z.read(model + ".sha256").decode().splitlines(), strict=True):
                if digest != gold[refs[model, "doc", 0].index(x)] or row["key"] != x["key"] or row["tokens"] != x["tokens"]:
                    raise ValueError(model)
            ticks = []
            for i, line in enumerate(z.read(model + ".layers").decode().splitlines()):
                n, layer, *values = map(int, line.split(","))
                if (n, layer) != (stages.LENGTHS[i // layers], i % layers) or len(values) != 9 or min(values) < 0:
                    raise ValueError(line)
                ticks.append(values)
            if len(ticks) != layers * len(stages.LENGTHS):
                raise ValueError(model)
            total = list(map(sum, zip(*ticks)))
            print(model, "Q/K/V, O, gate+up, down, GQA, other (%)",
                  [round(100 * t / sum(total), 2) for t in
                   (sum(total[:3]), total[3], sum(total[4:6]), *total[6:])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--models", type=Path, default=Path("G:/embed-lab/models"))
    parser.add_argument("--source", type=Path, default=r16.r14.WORK / "inputs")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if args.run:
        import os
        os.environ["MAOMI_BENCH_JEV_INT8"] = "1"
        stages.prepare = prepare
        args.mask = "10"
        args.output.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=stages.ROOT / "artifacts") as folder:
            tmp = Path(folder)
            stages.collect(args, stages.r10.reference(), tmp)
            report(tmp)
            with (args.output / "profile.zip").open("xb") as out:
                out.write((tmp / "profile.zip").read_bytes())
    report(args.output)
