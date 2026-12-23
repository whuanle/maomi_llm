"""Extract an identical, calibration-free split for COCOeval from each run."""
import argparse
import json
from pathlib import Path


def extract(source, dest, exclude):
    dest.mkdir(parents=True, exist_ok=False)
    seen = set()
    with (source / "boxes.jsonl").open() as predictions, (dest / "boxes.jsonl").open("w") as subset:
        for line in predictions:
            name = json.loads(line)["File"]
            if name in seen:
                raise ValueError(f"Duplicate {name}")
            seen.add(name)
            if name not in exclude:
                subset.write(line)
    if not exclude <= seen or len(seen) != 5000:
        raise ValueError(source)
    (dest / "summary.json").write_text(json.dumps(dict(source=str(source), samples=len(seen - exclude))))
    return seen


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--exclude", type=Path, default=Path("artifacts/coco/tune0.txt"))
    args = parser.parse_args()
    exclude = set(args.exclude.read_text().splitlines())
    if len(exclude) != 100:
        raise ValueError(args.exclude)
    reference = None
    for index, run in enumerate(args.runs):
        seen = extract(run, args.out / str(index), exclude)
        if reference is not None and seen != reference:
            raise ValueError("Different image sets")
        reference = seen
