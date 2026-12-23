"""Collect strict held-out metrics, including failures and exact scorer signatures."""
import json
import sys
from pathlib import Path

from report import load, write
from run import HERE

sys.path.insert(0, str(HERE / "reference"))
from score import audit


def collect():
    rows = []

    def add(platform, model, pair, method, score):
        assert score["count"] == 1012
        rows.append(dict(platform=platform, model=model, pair=pair, method=method, file=score["report"],
                         success=score["success"], count=score["count"], bleu=score["bleu"], chrF=score["chrf"],
                         failures=json.dumps(score["failures"], ensure_ascii=False), sha256=score["sha256"],
                         bleuSignature=score["bleuSignature"], chrFSignature=score["chrfSignature"]))

    for pair in ("en-zh", "zh-en"):
        source = HERE / f"reference/data/devtest.{pair}.jsonl"
        native = next((HERE / "acceptance").glob(f"qingyi.{pair}.*.base.json"))
        reports = [native, next((HERE / "paired").glob(f"qingyi.{pair}.devtest*.size2.json")),
                   HERE / f"reference/acceptance/ct2.devtest.{pair}.b2.w4x1.c8.r0.json",
                   HERE / f"reference/batched/devtest/{pair}.batch8.w1x4.r0.json",
                   HERE / f"reference/batched/devtest/{pair}.batch8.w1x2.r0.json"]
        greedy = list((HERE / "greedy").glob(f"qingyi.{pair}.devtest*.b1.*.json"))
        methods = ["baseline", "RunBatch 2", "CT2 single", "CT2 batch8", "CT2 batch8 2t"]
        assert len(greedy) == 1
        methods.append("greedy")
        reports.extend(greedy)
        comparison = audit(source, reports, 0)
        assert not comparison["comparisons"][0]["mismatches"]
        (HERE / f"validation/quality.{pair}.json").write_text(
            json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf8")
        for method, score in zip(methods, comparison["scores"], strict=True):
            add("Windows", "QingYi", pair, method, score)
        linux = HERE / "linux/devtest"
        reports = [next(linux.glob(f"qingyi.{pair}.*.{variant}.json")) for variant in ("base", "release")]
        methods = ["baseline", "release"]
        paired = HERE / f"linux/paired/qingyi.{pair}.devtest1012.b2.c8.w4.r0.size2.json"
        if paired.exists():
            reports.append(paired)
            methods.append("RunBatch 2")
        reports.extend([next(linux.glob(f"ct2.devtest.{pair}.*.json")),
                        HERE / f"linux/batched/devtest/{pair}.batch8.w1x4.r0.json"])
        comparison = audit(source, reports, 0)
        for check in comparison["comparisons"][:len(methods) - 1]:
            assert not check["mismatches"]
        methods.extend(["CT2 single", "CT2 batch8"])
        for method, score in zip(methods, comparison["scores"], strict=True):
            add("Linux", "QingYi", pair, method, score)

    for model in ("marian-f32", "marian-f16", "marian-q8_0", "small100", "m2m100"):
        data = load(HERE / f"encoder/quality/{model}.en-zh.devtest.audit.json")
        assert not data["comparisons"][0]["mismatches"]
        for method, score in zip(["baseline", "check"], data["scores"], strict=True):
            add("Windows", model, "en-zh", method, score)
    combined = load(HERE / "encoder/quality/marian-f32.en-zh.devtest.batched-audit.json")
    assert not combined["comparisons"][0]["mismatches"]
    add("Windows", "marian-f32", "en-zh", "BatchedAdapter", combined["scores"][1])
    for model, family in (("marian-f32", "marian"), ("small100", "small100"), ("m2m100", "m2m100")):
        folder = HERE / "reference/converted-acceptance"
        for path in sorted(folder.glob(f"{family}.float32.devtest.en-zh.1012.batch*.json")):
            comparison = audit(HERE / "reference/data/devtest.en-zh.jsonl", [path], 0)
            add("Windows", model, "en-zh", "CT2 F32 batch8", comparison["scores"][0])
    for model in ("plamo", "hunyuan", "index"):
        file = HERE / f"decoder/results/acceptance/{model}.audit.json"
        add("Windows", model, "en-zh", "BF16 batch3", load(file)["scores"][0])
    source = HERE / "reference/data/devtest.zh-en.jsonl"
    for model in ("small100", "m2m100"):
        report = HERE / f"encoder/quality/{model}.zh-en.devtest.audit.json"
        data = load(report)
        assert not data["comparisons"][0]["mismatches"]
        platform = "Linux" if model == "m2m100" else "Windows"
        for method, score in zip(["baseline", "check"], data["scores"], strict=True):
            add(platform, model, "zh-en", method, score)
        reference = HERE / "reference/converted-acceptance" / f"{model}.float32.devtest.zh-en.1012.batch8.w1x2.c8.r0.json"
        add("Windows", model, "zh-en", "CT2 F32 batch8", audit(source, [reference], 0)["scores"][0])
    for model in ("plamo", "hunyuan", "index"):
        windows = model == "plamo"
        directory = HERE / ("decoder/results" if windows else "linux") / "reverse-acceptance"
        report = directory / f"{model}.zh-en.devtest1012.c8.batch3.json"
        comparison = audit(source, [report], 0)
        if not windows:
            destination = HERE / "validation" / f"{model}.zh-en.audit.json"
            destination.write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf8", newline="\n")
        add("Windows" if windows else "Linux", model, "zh-en", "BF16 batch3", comparison["scores"][0])
    write("quality.csv", rows)


if __name__ == "__main__":
    collect()
