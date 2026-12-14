"""Publish an auditable comparison; never rank missing/failed inference as fast."""
import argparse
import json
from pathlib import Path

from download import read_json, write_json

ROOT = Path(__file__).resolve().parents[2]


def number(value, digits=2):
    return "—" if value is None else f"{value:,.{digits}f}"


def gib(value):
    return number(value / 1024 ** 3, 2) if value is not None else "—"


def quality(result):
    score = result.get("quality", {})
    if result["task"] == "translation":
        flores = score.get("flores", {})
        return f"BLEU {number(flores.get('bleu'))}; chrF {number(flores.get('chrf'))}"
    if result["task"] == "ocr":
        return f"CER {number(score.get('cer'), 4)}; 去空白 CER {number(score.get('nonWhitespaceCer'), 4)}"
    choice = score.get("choice-all", {})
    return f"分类 {number(choice.get('accuracy'), 3)}; 是非 {number(score.get('noul', {}).get('accuracy'), 3)}; 打分 MAE {number(score.get('score', {}).get('maeOnValid'), 3)}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", default="G:/models/maomi-bench")
    parser.add_argument("--results", default=str(ROOT / "artifacts/community-reference/results"))
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    results = Path(args.results)
    models = read_json(Path(__file__).with_name("catalog.json"))["models"]
    lock = read_json(Path(args.model_root) / "catalog.lock.json")
    status = read_json(Path(args.model_root) / "download-status.json")
    expected = sum(f["bytes"] for m in lock["models"] for f in m["files"])
    model_rows = []
    lines = ["# 社区模型本机评测结果", "", "日期：2026-12-08（Asia/Shanghai）。10 个模型系统；飞桨 det/rec 合计为一个 OCR 系统。", "",
             f"模型根目录：`{args.model_root}`。下载完整状态：**{status.get('complete')}**；固定清单文件合计 **{expected:,} B（{gib(expected)} GiB）**，不包括外部参考运行环境。", "",
             "这些是初步本机实验；参考框架与 Maomi 引擎结果分别报告。完整方法和语料边界见 [评测说明](../../../docs/benchmarks/community-models.md)。", "",
             "## 参考模型：CPU 4 线程", "", "F32 为默认；JevOS 为官方 OpenVINO INT8 且含本地 HTTP。它们不代表纯 C# 引擎成绩。不同后端/精度的时间不能解释成纯模型架构优劣。", "",
             "| 系统 | 状态 / 成功样本 | 质量 | 启动加载 ms | 首次 ms | 固定首样本热 p50 ms | 完整语料热 p50 / p95 ms | 峰值工作集 GiB | 峰值 private GiB |", "|---|---|---|---:|---:|---:|---|---:|---:|"]
    for model in models:
        if model["id"] == "pp-ocrv6-small-rec":
            continue
        path = results / f"{model['id']}-t4.json"
        label = model.get("group", model["id"])
        label = "pp-ocrv6-small (det+rec)" if model["id"] == "pp-ocrv6-small-det" else label
        if not path.exists():
            result = {"model": model["id"], "task": model["task"], "status": "not-run"}
            lines.append(f"| {label} | 未运行 | — | — | — | — | — | — | — |")
        else:
            result = read_json(path)
            state = f"{result.get('status')} {result.get('successfulSamples', 0)}/{result.get('corpusSamples', 0)}"
            eligible = result.get("status") == "complete"
            result["eligibleForComparison"] = eligible
            warm = result.get("warm", {})
            workload = result.get("warmWorkload", {})
            lines.append(f"| [{label}]({path.name}) | {state} | {quality(result) if eligible else '未完成，不排优胜'} | {number(result.get('loadMs'))} | {number(result.get('firstInferenceMs'))} | {number(warm.get('p50Ms'))} | {number(workload.get('p50Ms'))} / {number(workload.get('p95Ms'))} | {gib(result.get('peakWorkingSetBytes'))} | {gib(result.get('peakPrivateBytes'))} |")
        model_rows.append(result)
    lines += ["", "固定首样本默认仅额外重复 3 次；完整语料有不同长度输入。分位数不能混用，也不构成充分的尾延迟统计。FLORES 48 条、OCR 24 张合成图、决策 60 条小样本；不能推导完整公开榜单成绩或真实业务质量。", "",
              "## Maomi 原生引擎", ""]
    native_path = results / "maomi-catalog.json"
    native = read_json(native_path) if native_path.exists() else None
    if native:
        supported = sum(r["compute"] == "Supported" for r in native["results"])
        lines += [f"候选组件 {len(native['results'])} 个，Compute=Supported {supported} 个。文件校验通过不代表架构可执行。", "",
                  "| 组件 | 资产 | 容器 / 架构 | Compute | 实际加载 ms | 首次推理 μs | 原因 |", "|---|---|---|---|---:|---:|---|"]
        for row in native["results"]:
            reason = "; ".join(i["code"] for i in row["capabilityIssues"])
            lines.append(f"| {row['id']} | {row['assetStatus']} | {row['containerStatus']} / {row['architecture']} | {row['compute']} | {number(row['loadMs'])} | {number(row['firstInferenceUs'])} | {reason} |")
    else:
        lines.append("候选模型的原生能力扫描尚未完成；不填写推理或加载成绩。")
    engine_rows = []
    for path in sorted(results.glob("engine-*.json")):
        if path.name == "engine-build.json":
            continue
        report = read_json(path)
        for row in report["results"]:
            engine_rows.append({"file": path.name, "mode": report["modeSelected"], "threads": report["threads"], "sessions": report["sessions"], **row})
    if engine_rows:
        lines += ["", "以下仅为独立的 21KB 循环事件模型，不是三个文本决策候选。load 行为持续反复解析/映射同一个已缓存文件；process cold 不等于 OS cold。", "",
                  "| Provider / 模式 / 线程 / 会话 | ops/s | 首操作 μs | p50 / p95 / p99 μs | 受控峰值 B | 进程峰值工作集 MiB |", "|---|---:|---:|---|---:|---:|"]
        for row in engine_rows:
            lines.append(f"| [{row['provider']} / {row['mode']} / {row['threads']} / {row['sessions']}]({row['file']}) | {number(row['throughputPerSecond'], 0)} | {number(row['firstOperationUs'], 3)} | {number(row['p50Us'], 3)} / {number(row['p95Us'], 3)} / {number(row['p99Us'], 3)} | {row['controlledHighWaterBytes']:,} | {number(row['peakWorkingSetBytes'] / 1024 ** 2)} |")
    lines += ["", "## 资源解释与当前结论", "",
              "- 以模型文件大小估计最低权重存储，以实际峰值工作集/private commit 了解参考运行环境的开销。FP32 展开、图像切块、上下文长度、输出 token 和 KV/中间激活都可能让 RAM 远大于下载文件。", 
              "- 同一模型的 Q8 GGUF 与 OpenVINO INT8 是替代格式，不能相加后当作运行内存。不同框架的峰值不等于 Maomi 未来实现的峰值。", 
              "- 每模型的 tensor/dtype 计量与 KV 公式见 [resource-inventory.json](resource-inventory.json)。缓存公式仅计 payload，尚未加 workspace、tokenizer、运行时和并发请求。", 
              "- 候选模型原生未支持时，模型参考成绩可用于选型，不能证明本引擎能以该速度运行。须完成对应纯 C# 架构、GGUF profile、分词与前后处理后，按同一语料重新验收。", 
              "- 并发容量需要区分共享权重与每会话激活。当前只有事件模型有原生多会话测量；其他模型不提供未经实测的并发容量或最低服务器规格。", ""]
    incomplete = [r["model"] for r in model_rows if r.get("status") != "complete"]
    lines.append("参考评测仍未完成：" + "、".join(incomplete) + "。" if incomplete else "十个系统的参考初测均已完成；请按具体任务、语言和质量/速度/内存取舍阅读原始分数。")
    if not incomplete:
        by_id = {row["model"]: row for row in model_rows}
        pp = by_id["pp-ocrv6-small-det"]
        light = by_id["lightonocr-3-0.8b"]
        hy = by_id["hy-mt2-1.8b"]
        marian = by_id["opus-mt-en-zh"]
        jevos = by_id["jevos-v4"]
        highlights = ["## 本轮选型结论", "", "范围：上述小样本、CPU 4 线程、记录的参考后端和精度；以下是本轮取舍，不是通用排行榜。", "",
            f"- **低资源 OCR：PP-OCRv6 Small**。完整语料热 p50 {number(pp['warmWorkload']['p50Ms'])} ms，峰值工作集 {gib(pp['peakWorkingSetBytes'])} GiB；去空白 CER {number(pp['quality']['nonWhitespaceCer'] * 100)}%，严格 CER {number(pp['quality']['cer'] * 100)}%。",
            f"- **OCR 字符准确率：LightOnOCR-3 0.8B**。去空白 CER {number(light['quality']['nonWhitespaceCer'] * 100)}%，严格 CER {number(light['quality']['cer'] * 100)}%；热语料 p50 {number(light['warmWorkload']['p50Ms'])} ms，峰值工作集 {gib(light['peakWorkingSetBytes'])} GiB。",
            f"- **翻译质量：HY-MT2 1.8B**。FLORES 子集 BLEU {number(hy['quality']['flores']['bleu'])}、chrF {number(hy['quality']['flores']['chrf'])}，边界保留 {hy['quality']['boundary']['literalPass']}/{hy['quality']['boundary']['literalSamples']}；当前 F32 参考峰值工作集 {gib(hy['peakWorkingSetBytes'])} GiB、private {gib(hy['peakPrivateBytes'])} GiB，热语料 p50 {number(hy['warmWorkload']['p50Ms'])} ms。",
            f"- **低资源英中翻译：Marian**。热语料 p50 {number(marian['warmWorkload']['p50Ms'])} ms，峰值工作集 {gib(marian['peakWorkingSetBytes'])} GiB；BLEU {number(marian['quality']['flores']['bleu'])}，边界保留 {marian['quality']['boundary']['literalPass']}/{marian['quality']['boundary']['literalSamples']}，有邮件字符串被改坏的实际样本。NLLB 的其他语种本轮未测。",
            f"- **决策参考方案：JevOS v4 / OpenVINO INT8**。路由 {number(jevos['quality']['choice-all']['accuracy'] * 100)}%、是非 {number(jevos['quality']['noul']['accuracy'] * 100)}%、打分 MAE {number(jevos['quality']['score']['maeOnValid'], 3)}；热语料 p50 {number(jevos['warmWorkload']['p50Ms'])} ms，峰值工作集 {gib(jevos['peakWorkingSetBytes'])} GiB。Qwen3 JevEmbed 路由准确率较好，但本轮是非题只有 50%；决策三种任务须分别评估。", ""]
        if native:
            highlights += ["**引擎结论：候选模型原生可执行数为 0。** 现有引擎只运行独立的循环事件 JEV 基线。JevOS 的 GGUF 首先触及默认元数据分配预算，尚未进入架构/计算验证。应先增加固定架构适配和有界 tokenizer/元数据支持，再测这些候选的 C# 推理与服务器容量。", ""]
        lines[8:8] = highlights
    output = Path(args.output) if args.output else results / "summary.md"
    output.write_text("\n".join(lines) + "\n", "utf-8")
    write_json(results / "summary.json", {"modelResults": model_rows, "nativeCapabilities": native, "engineBaselines": engine_rows, "downloadComplete": status.get("complete")})
    print(output)


if __name__ == "__main__":
    main()
