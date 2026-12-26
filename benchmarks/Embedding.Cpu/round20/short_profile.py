"""Use the round 13 single-session profiler on four short queries."""
import argparse
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from round13 import profile  # noqa: E402


def prepare(tmp):
    # Inputs below 32 tokens use Attend's short branch, bypassing GQA.Run.
    original(tmp)
    path = tmp / "JevEmbedModel.cs"
    text = path.read_text(encoding="utf8")
    start = "Attend(q.Slice(qOffset, qSize),"
    end = "constants, rows, length, ct);"
    text = profile.replace(text, start, "LayerProfile.Enter(); " + start)
    text = profile.replace(text, end, end + " LayerProfile.Leave(7);")
    path.write_text(text, encoding="utf8")


original = profile.prepare


def run(args):
    profile.prepare = prepare
    refs = profile.r10.reference()
    queries = {(model, "doc", 0): refs[model, "query", 0] for model in profile.LAYERS}
    profile.LENGTHS = (6, 11, 16, 23)
    path = args.output / "profile.csv"
    if args.run:
        args.mask = "10"
        args.output.mkdir(parents=True, exist_ok=True)
        if path.exists() or (args.output / "profile.zip").exists():
            raise FileExistsError(args.output)
        (profile.ROOT / "artifacts").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=profile.ROOT / "artifacts") as folder:
            tmp = Path(folder)
            for model in profile.LAYERS:
                shutil.copyfile(args.source / f"{model}-query-0.tsv", tmp / f"{model}-doc-0.tsv")
            args.source = tmp
            profile.collect(args, queries, tmp)
            table = profile.summary(tmp, queries)
            shutil.copyfile(tmp / "profile.zip", args.output / "profile.zip")
            path.write_bytes(table)
    table = profile.summary(args.output, queries)
    if table != path.read_bytes():
        raise ValueError("Short query profile changed")
    print(table.decode(), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--source", type=Path, default=profile.ROOT / "artifacts/r14/inputs")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--models", type=Path, default=Path("G:/embed-lab/models"))
    run(parser.parse_args())
