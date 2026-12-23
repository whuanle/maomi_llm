"""Rebuild the FLORES-200 splits from the original Meta archive and verify their identities."""
import argparse
import hashlib
import json
import random
import tarfile
import unicodedata
from pathlib import Path

import sentencepiece as sp

ROOT = Path(__file__).parent
ARTIFACTS = Path("F:/workspace/maomi_llm/artifacts")
QINGYI = ARTIFACTS / "mt-small-test-1215/more/qingyi"
ARCHIVE = ARTIFACTS / "model-research/translation/flores200_dataset.tar.gz"
LANGUAGES = dict(en="eng_Latn", zh="zho_Hans", ja="jpn_Jpan", fr="fra_Latn")
PAIRS = ("en-zh", "zh-en", "en-ja", "ja-en", "en-fr", "fr-en", "zh-ja", "ja-zh", "zh-fr", "fr-zh")
SEED = 20261223


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalized(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def write_rows(directory, name, data):
    filename = directory / (name + ".jsonl")
    with filename.open("w", encoding="utf8", newline="\n") as file:
        for row in data:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return dict(rows=len(data), sha256=digest(filename))


def read_archive(archive, manifest):
    result = {}
    with tarfile.open(archive) as tar:
        for split, size in [("dev", 997), ("devtest", 1012)]:
            texts = {}
            for lang, code in LANGUAGES.items():
                filename = f"{split}/{code}.{split}"
                raw = tar.extractfile("./flores200_dataset/" + filename).read()
                manifest["members"][filename] = hashlib.sha256(raw).hexdigest()
                lines = raw.decode("utf8").rstrip("\n").split("\n")
                if len(lines) != size or any(not text.strip() for text in lines):
                    raise ValueError(f"Unexpected length or empty sentence in {filename}")
                texts[lang] = lines
            result[split] = texts
    return result["dev"], result["devtest"]


def prepare(args):
    manifest = dict(dataset="FLORES-200", url="https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz",
                    attribution="Meta AI / NLLB Team, FLORES-200, CC BY-SA 4.0",
                    license="https://creativecommons.org/licenses/by-sa/4.0/",
                    archiveSha256=digest(args.archive), spmSha256=digest(args.spm), seed=SEED,
                    sentencepiece=sp.__version__, languages=LANGUAGES, members={}, files={})
    if manifest["archiveSha256"] != "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6":
        raise ValueError("Unexpected FLORES release")
    if manifest["spmSha256"] != "566aedad5a9b2d88596f81169bd4a764fd9e50eb58295fb314a29365ce606403":
        raise ValueError("Unexpected SentencePiece model")
    dev, devtest = read_archive(args.archive, manifest)
    spm = sp.SentencePieceProcessor(model_file=str(args.spm))
    held = {normalized(t) for sentences in devtest.values() for t in sentences}
    used = set(held)
    eligible = []
    for index in range(len(dev["en"])):
        keys = {normalized(dev[lang][index]) for lang in LANGUAGES}
        if not keys & used:
            eligible.append(index)
            used.update(keys)
    random.Random(SEED).shuffle(eligible)
    pools = {"warmup": eligible[:125], "tune": eligible[125:375], "dev": eligible[375:875]}
    manifest["excludedDevLines"] = sorted(set(range(1, 998)) - {i + 1 for i in eligible})
    manifest["reservedLongLines"] = sorted(i + 1 for i in eligible[875:])
    manifest["devtestDuplicateCounts"] = {
        lang: len(lines) - len({normalized(t) for t in lines}) for lang, lines in devtest.items()
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for pair in PAIRS:
        source, target = pair.split("-")
        lengths = [len(spm.encode(text)) for text in dev[source]]
        ordered = sorted(lengths[i] for i in eligible)
        thresholds = [ordered[len(ordered) * q // 5] for q in range(1, 5)]

        def row(split, i, group):
            corpus = devtest if split == "devtest" else dev
            text = corpus[source][i]
            return dict(id=f"flores200.{'devtest' if split == 'devtest' else 'dev'}.{i+1:04d}.{pair}",
                        source=source, target=target, text=text, reference=corpus[target][i],
                        group=group, refTokens=len(spm.encode(text)), line=i+1)

        for split, count in (("warmup", 2), ("tune", 8), ("dev", 20)):
            rng = random.Random(f"{SEED}/{source}/{split}")
            samples = []
            for band in range(5):
                candidates = [i for i in pools[split] if sum(lengths[i] > t for t in thresholds) == band]
                samples.extend(row(split, i, f"q{band+1}") for i in rng.sample(candidates, count))
            rng.shuffle(samples)
            name = f"{split}.{pair}"
            manifest["files"][name] = dict(**write_rows(args.output, name, samples),
                                           inclusiveUpperBounds=thresholds)
        name = f"devtest.{pair}"
        manifest["files"][name] = write_rows(args.output, name, [row("devtest", i, "devtest") for i in range(1012)])
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf8", newline="\n")
    print(len(manifest["files"]), "manifests", len(eligible), "eligible dev",
          manifest["devtestDuplicateCounts"], "devtest duplicates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--spm", type=Path, default=QINGYI / "spm.model")
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    prepare(parser.parse_args())
