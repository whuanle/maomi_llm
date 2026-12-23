"""Verify the current bilingual OCR benchmark pages using the VM run summaries."""
import csv
import io
import math
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "vm" / "results"
LANGUAGE_ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[2] / "maomi-docs/docs/zh/maomi_runtime"
FILES = ("04-ocr.md", "01-download.md", "appendix/01-model-performance.md", "appendix/04-benchmarks.md")
DATASETS = {"rctw": 120, "total": 300}
CHARTS = {"rate", "latency", "stages", "memory", "accuracy"}


def read(path):
    return path.read_text(encoding="utf-8-sig")


def check(root):
    docs = [read(root / name) for name in FILES]
    article, download, performance, reproduction = docs
    combined = "\n".join(docs + [read(root / "map.json")])
    assert not (root / "appendix/ocr-history.md").exists()
    assert not re.search(r"ocr-(?:history|ten-|current-|cpu-2026|beta3-windows|v6-windows)", combined)
    assert "b5103a5" in article and "WHPX" in article and "172,032,000" in article
    found = set(re.findall(r"images/ocr-vm-([a-z]+)\.svg", article))
    assert found == CHARTS, found
    charts = {}
    for chart in found:
        text = read(root / "images" / f"ocr-vm-{chart}.svg")
        svg = ET.fromstring(text)
        assert svg.get("viewBox") and not re.search(r"script|href=|NaN|Infinity", text, re.I)
        charts[chart] = text

    def rows(name, count=None):
        filename = f"ocr-vm-{name}.csv"
        assert f"/{root.parent.name}/maomi_runtime/data/{filename})" in article, filename
        content = read(RESULTS / filename)
        assert content == read(root / "data" / filename), filename
        assert not re.search(r"(?i)[A-Z]:[\\/]|/lab/|NaN|Infinity|\{\{", content)
        records = list(csv.DictReader(io.StringIO(content)))
        assert count is None or len(records) == count
        assert all(None not in x and None not in x.values() for x in records)
        assert not {"text", "path", "output", "label", "prediction", "sha256"} & records[0].keys()
        return records

    groups = defaultdict(list)
    for row in rows("network", 82):
        d, cpu, sessions = row["dataset"], int(row["vCPU"]), int(row["sessions"])
        assert int(row["images"]) == DATASETS[d]
        assert math.isclose(float(row["rate"]) * float(row["wallSec"]), DATASETS[d], rel_tol=1e-6)
        groups[d, cpu, sessions, row["engine"]].append(row)
    for d in DATASETS:
        for cpu, sessions in ((1, 1), (4, 1), (4, 2), (4, 4)):
            for engine in ("maomi", "ov", "torch") if sessions == 4 else ("maomi", "ov"):
                group = groups[d, cpu, sessions, engine]
                assert sorted(int(x["run"]) for x in group) == list(range(1, 4 if cpu == 1 else 6))
                rate = format(median(float(x["rate"]) for x in group), ".2f")
                latency = format(median(float(x["p95"]) for x in group), ".2f")
                assert rate in article and latency in article, group[0]
                if cpu == 4:
                    assert f">{rate}</text>" in charts["rate"]
                if engine == "maomi" and sessions == 4:
                    assert rate in download and rate in performance

    http = rows("http", 13)
    assert sum(int(x["requests"]) for x in http) == 4920
    for row in http:
        assert row["clients"] == "8" and row["success"] == row["requests"]
        assert row["boxDiffPages"] == "0"
        if row["mode"] == "page":
            assert row["textDiffPages"] == row["confidenceDiffPages"] == "0"
        assert math.isclose(float(row["rate"]) * float(row["wallSec"]), int(row["success"]), rel_tol=1e-6)
    for mode in ("web", "page"):
        for d in DATASETS:
            group = [x for x in http if x["mode"] == mode and x["dataset"] == d and x["cycles"] == "1"]
            assert len(group) == 3
            for metric in ("rate", "p50", "p95", "queueP95", "peakMiB"):
                value = format(median(float(x[metric]) for x in group), ".2f")
                assert value in article, (d, mode, metric, value)
                if metric == "rate":
                    assert value in download and value in performance
            if mode == "page":
                for stage in ("queue", "decode", "detect", "recognition"):
                    value = format(median(float(x[stage + "MsMean"]) for x in group), ".2f")
                    assert f">{value}</text>" in charts["stages"]
    sustained, = [x for x in http if x["cycles"] == "20"]
    assert sustained["requests"] == "2400" and sustained["boxes"] == "9600"
    memory = rows("memory")
    assert len(memory) > 400 and max(float(x["rssMiB"]) for x in memory) == float(sustained["peakMiB"])
    assert float(memory[-1]["seconds"]) == float(sustained["wallSec"])
    assert all(f'{float(sustained[k]):.2f}' in article for k in ("wallSec", "rate", "peakMiB", "p95"))
    assert "ocr-vm-network.csv" in reproduction and "ocr-vm-http.csv" in reproduction

    for row in rows("proof", 2):
        assert int(row["sha256Matches"]) == int(row["images"]) == DATASETS[row["dataset"]]
        assert int(row["fp32Values"]) == int(row["images"]) * 640 * 640 and row["sessions"] == "4"
    quality, = rows("quality", 1)
    assert quality["images"] == "297"
    for field in ("precision", "recall", "f1", "exact_spot_f1"):
        assert f"{float(quality[field]):.2f}%" in article
    selected = [x for x in rows("lines", 27) if x["selected"] == "1"]
    assert len({x["model"] for x in selected}) == len(selected) == 21
    for x in selected:
        assert x["lines"] == "176" and x["characters"] == "1035"
        assert math.isclose(int(x["edits"]) * 100 / 1035, float(x["cerPct"]), abs_tol=1e-7)
        expected = f'| {x["correct"]} | {float(x["cerPct"]):.2f}% | {float(x["p50"]):.2f} | {float(x["p95"]):.2f} |'
        assert expected in article, x
        if x["model"].startswith("pp-"):
            assert f'`{x["model"]}` {expected}' in article
            assert any(x["model"] in s and s.endswith(f'| {float(x["p50"]):.2f} | {x["correct"]} |')
                       for s in download.splitlines())
    pages = defaultdict(list)
    for x in rows("pages", 180):
        pages[x["model"], x["page"]].append(x)
    assert len(pages) == 36
    for group in pages.values():
        assert sorted(int(x["run"]) for x in group) == [1, 2, 3, 4, 5]
        assert f'{median(float(x["fullMs"]) for x in group):.2f}' in article
    print(f"OK {root}: 82 detector runs, 4920 HTTP requests, 21 line entries, 36 page groups, 5 charts")


if __name__ == "__main__":
    for language in ("zh", "en"):
        check(LANGUAGE_ROOT.parents[1] / language / "maomi_runtime")
