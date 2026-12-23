"""Generate bilingual article charts and downloadable, per-round records."""
import csv
import json
import shutil
import sys
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import mean, median
from xml.etree import ElementTree

from run import HERE

docs = Path(sys.argv[1])
variant = sys.argv[2] if len(sys.argv) > 2 else "quiet"
colors = ("#53647f", "#04776b", "#a34815")


def csv_rows(name):
    with (HERE / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def raw(path):
    return json.loads(path.read_bytes())


def figure(path, title, subtitle, labels, groups):
    width = 960
    height = 116 + len(groups) * 87
    items = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="chart-title chart-desc">',
             f'<title id="chart-title">{escape(title)}</title><desc id="chart-desc">{escape(subtitle)}</desc>',
             '<rect width="100%" height="100%" rx="10" fill="#f8fafc"/>',
             '<g font-family="Inter,Segoe UI,Microsoft YaHei,sans-serif" fill="#162942">']

    def text(x, y, value, size=16, weight=400):
        items.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{escape(str(value))}</text>')

    text(24, 34, title, 23, 650)
    text(24, 61, subtitle, 15)
    for i, name in enumerate(labels):
        x = 24 + i * 294
        items.append(f'<rect x="{x}" y="81" width="13" height="13" fill="{colors[i]}" rx="2"/>')
        text(x + 21, 93, name, 16, 600)
    for index, (name, values, maximum, decimals) in enumerate(groups):
        y = 111 + index * 87
        text(24, y + 36, name, 16, 600)
        items.append(f'<path d="M240 {y}h1v68h-1" fill="#aab7c7"/>')
        for j, value in enumerate(values):
            bar = 578 * value / maximum
            yy = y + j * 22 + 3
            items.append(f'<rect x="241" y="{yy}" width="{bar:.2f}" height="15" rx="3" fill="{colors[j]}"/>')
            text(round(250 + bar, 2), yy + 13, f"{value:,.{decimals}f}", 15, 600)
    items.append("</g></svg>")
    svg = "\n".join(items) + "\n"
    ElementTree.fromstring(svg)
    path.write_text(svg, encoding="utf-8")


def read_series(pair, clients):
    base = f"fifo/qingyi.{pair}.dev100.b2.c{clients}.w{min(clients, 4)}."
    ct = "reference/formal/" + ("dev" if clients == 1 else "fifo") + "/ct2.dev." + pair + ".b2."
    if variant == "quiet":
        prefix = base.replace("fifo/", "quiet/")
        ref = (f"quiet/dev/{pair}.batch1.w4x1.json" if clients == 8 else
               f"quiet/ct2.dev.{pair}.b2.w" + ("1x4" if clients == 1 else "4x1") + f".c{clients}.json")
        rows = [series[prefix + tag + ".json"] for tag in ("base", "pair")] + [series[ref]]
        assert all(int(r["rounds"]) == 3 and int(r["success"]) == 300 for r in rows)
        return rows
    if variant == "release":
        base = base.replace("fifo/", "final/")
        ct = "final/ct2.dev." + pair + ".b2."
    rows = [series[base + tag + ".json"] for tag in ("base", variant)]
    rows.append(series[ct + ("w1x4" if clients == 1 else "w4x1") + f".c{clients}.json"])
    assert all(int(r["rounds"]) == 3 and int(r["success"]) == 300 for r in rows)
    return rows


series = {r["series"]: r for r in csv_rows("summary.csv")}
round_files = defaultdict(list)
for record in csv_rows("rounds.csv"):
    fields = record["file"].split(".")
    key = ".".join(f for f in fields if not (f.startswith("r") and f[1:].isdigit()))
    round_files[key].append(record["file"])
diagnostic = csv_rows("stages.csv")
samples = defaultdict(list)
for row in diagnostic:
    if row["variant"] == "en-zh.base":
        samples[row["id"]] = [int(row["source"]), int(row["generated"])]
by_length = defaultdict(list)
for line in (HERE / "reference/data/dev.en-zh.jsonl").read_bytes().splitlines():
    item = json.loads(line)
    by_length[item["group"]].append(samples[item["id"]])
assert all(len(items) == 20 for items in by_length.values())

scores = []
for direction in ("en-zh", "zh-en"):
    file = HERE / f"reference/audit/paired.devtest.{direction}.json"
    group = raw(file)["scores"]
    scores.append((direction, [group[0], next(x for x in group if "ct2." in x["report"])]))

for locale in ("zh", "en"):
    zh = locale == "zh"
    module = docs / locale / "maomi_runtime"
    images = module / "images"
    data = module / "data"
    labels = ["原版 C#", "优化 C#", "CTranslate2"] if zh else ["Original C#", "Optimized C#", "CTranslate2"]
    metrics = []
    for key, name, decimals in (("rate", "成功句/秒" if zh else "Sentences/s", 2),
                                ("p95", "P95 · ms", 1), ("peak", "峰值 MiB" if zh else "Peak MiB", 1)):
        values = [float(r[key]) / (1048576 if key == "peak" else 1) for r in read_series("en-zh", 8)]
        metrics.append((name, values, max(values) * 1.04, decimals))
    figure(images / "translation-cpu-capacity.svg",
           "QingYi 英译中 · 8 路请求" if zh else "QingYi English to Chinese · 8 clients",
           "四个性能核，每轮 100 句，三轮中位数。各行独立刻度。" if zh else
           "Four performance cores, 100 requests per round. Median of three rounds. Independent row scales.",
           labels, metrics)
    if variant == "quiet":
        comparisons = []
        for machine, folder, ref in (("Intel", "quiet", "quiet/dev"), ("AMD", "linux/paired", "linux/batched/dev")):
            for pair in ("en-zh", "zh-en"):
                prefix = f"{folder}/qingyi.{pair}.dev100.b2.c8.w4."
                methods = ("pair", "double") if machine == "Intel" else ("size1", "size2")
                values = [float(series[prefix + method + ".json"]["rate"]) for method in methods]
                values.append(float(series[f"{ref}/{pair}.batch8.w1x4.json"]["rate"]))
                comparisons.append((machine + " · " + pair.upper(), values, 65, 2))
        ceiling = max(max(row[1]) for row in comparisons) * 1.05
        figure(images / "translation-cpu-batches.svg",
               "四核八路 · 每秒完成句数" if zh else "Four cores and eight clients · completed sentences/s",
               "Intel 使用 Windows，AMD 使用 Linux。相同 INT8 权重和双候选，三轮中位数。" if zh else
               "Intel on Windows and AMD on Linux. Identical INT8 files, beam 2, medians of three runs.",
               ["C# 单句", "C# 两句一组", "CT2 八句一组"] if zh else ["C# single", "C# pairs", "CT2 groups of eight"],
               [(name, values, ceiling, decimals) for name, values, _, decimals in comparisons])
        families = []
        for label, model in [("Marian F32", "marian-f32"), ("Marian F16", "marian-f16"),
                             ("Marian Q8_0", "marian-q8_0"), ("SMALL-100", "small100"), ("M2M100-418M", "m2m100")]:
            prefix = f"light-final/{model}.en-zh.dev100.b2.c8.w4."
            pair_rates = [float(series[prefix + method + ".json"]["rate"]) for method in ("base", "release")]
            if model == "marian-f32":
                pair_rates[1] = float(series["marian-batched/marian-f32.en-zh.dev100.b2.c8.w8.marian-batch.json"]["rate"])
            families.append((label, pair_rates, max(pair_rates) * 1.06, 3))
        for label, model in [("PLaMo", "plamo"), ("Hy-MT3", "hunyuan"), ("IndexTranslate", "index")]:
            pair_rates = [float(series[f"matrix/{model}.en-zh.dev100.b2.c8.w1.base.json"]["rate"]),
                          float(series[f"decoder/results/batch/{model}.en-zh.dev100.c8.batch3.json"]["rate"])]
            families.append((label + " BF16", pair_rates, max(pair_rates) * 1.06, 3))
        figure(images / "translation-cpu-families.svg",
               "英译中 · 四核八路每秒完成句数" if zh else "English to Chinese · four cores, eight clients, sentences/s",
               "各行独立刻度。Marian F32 合并词表投影，最后三种 BF16 模型最多三句合批。" if zh else
               "Independent scales. Marian F32 shares vocabulary scans. The last three BF16 models group up to three inputs.",
               ["原版 C#", "优化 C#"] if zh else ["Original C#", "Optimized C#"], families)
    stages = []
    for key, cn, en in [("encode", "编码及交叉 K/V", "Encode and cross KV"), ("first", "解码首步", "First step"),
                        ("decode", "后续解码", "Later steps"), ("search", "搜索", "Search")]:
        if variant == "quiet":
            vals = [median(mean(float(r[key]) for r in diagnostic if r["variant"] == f"en-zh.r{i}.{tag}")
                           for i in range(3)) for tag in ("base", "pair")]
        else:
            vals = [mean(float(r[key]) for r in diagnostic if r["variant"] == "en-zh." + tag) for tag in ("base", "v4")]
        stages.append((cn if zh else en, vals, 1, 2))
    ceiling = 1.07 * max(max(row[1]) for row in stages)
    stages = [(name, values, ceiling, decimals) for name, values, _, decimals in stages]
    figure(images / "translation-cpu-stages.svg",
           "单核诊断 · 每句平均毫秒" if zh else "Single-core profile · mean ms per sentence",
           "英译中 100 句。解码包含词表投影，搜索单列。各版本只使用一个核。" if zh else
           "100 English inputs. Decode includes vocabulary projection. Search is separate. Each run uses one core.",
           [labels[0], labels[1]], stages)
    lengths = [(f"Q{i+1}", [mean(x[0] for x in group), mean(x[1] for x in group)], 85, 1)
               for i, (_, group) in enumerate(sorted(by_length.items()))]
    figure(images / "translation-cpu-lengths.svg",
           "QingYi 英译中 · 实际词元长度" if zh else "QingYi English to Chinese · observed lengths",
           "按参考分词长度分五组，每组 20 条。输入含方向及 EOS，输出排除 BOS 和 EOS。" if zh else
           "20 inputs per group. Source includes the direction and EOS. Output excludes BOS and EOS.",
           ["平均输入词元", "平均输出词元"] if zh else ["Mean input tokens", "Mean output tokens"], lengths)
    quality = []
    for direction, pair in scores:
        for metric in ("bleu", "chrf"):
            quality.append((direction.upper() + " · " + ("BLEU" if metric == "bleu" else "chrF"),
                            [r[metric] for r in pair], 60, 3))
    figure(images / "translation-cpu-quality.svg",
           "QingYi · FLORES-200 devtest" if zh else "QingYi · FLORES-200 devtest",
           "每方向 1,012 句，双候选。原版与优化版 C# 译文相同。" if zh else
           "1,012 sentences per direction, beam 2. Both C# builds returned identical translations.",
           ["C#", "CTranslate2 单句" if zh else "CTranslate2 single row"], quality)
    for src in ("summary", "rounds", "stages", "stream", "quality", "lengths", "capacity"):
        shutil.copyfile(HERE / (src + ".csv"), data / ("translation-cpu-" + src + ".csv"))
    for source in ("http-length", "http-minutes", "document-quality", "documents"):
        shutil.copyfile(HERE / "validation" / (source + ".csv"), data / ("translation-cpu-" + source + ".csv"))
    archive = dict(variant=variant, metrics=scores, rows=[])
    for direction in ("en-zh", "zh-en"):
        for c in (1, 8, 32):
            for row in read_series(direction, c):
                for filename in round_files[row["series"]]:
                    report = raw(HERE / filename)
                    archive["rows"].append(dict(file=filename, assembly=report["summary"].get("assembly"),
                        seconds=report["summary"]["seconds"], requests=[
                            [r["id"], r["status"], r["ms"], r["queueMs"], r["output"]["inputTokens"],
                             r["output"]["generated"]] for r in report["results"]]))
    assert len(archive["rows"]) == 54
    if variant == "quiet":
        archive["batches"] = []
        for pair in ("en-zh", "zh-en"):
            for name in (f"quiet/qingyi.{pair}.dev100.b2.c8.w4.double.json",
                         f"quiet/dev/{pair}.batch8.w1x4.json",
                         f"linux/paired/qingyi.{pair}.dev100.b2.c8.w4.size2.json",
                         f"linux/batched/dev/{pair}.batch8.w1x4.json"):
                assert len(round_files[name]) == 3
                for filename in round_files[name]:
                    report = raw(HERE / filename)
                    archive["batches"].append(dict(file=filename, assembly=report["summary"].get("assembly"),
                        seconds=report["summary"]["seconds"], requests=[
                            [r["id"], r["status"], r["ms"], r["queueMs"], r["output"]["inputTokens"],
                             r["output"]["generated"]] for r in report["results"]]))
        assert len(archive["batches"]) == 24
    archive["fields"] = ["id", "status", "ms", "queueMs", "inputTokens", "generated"]
    (data / "translation-cpu-requests.json").write_text(json.dumps(archive, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
