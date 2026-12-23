"""Draw and export round-two charts from verified CSV files."""
import argparse
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TABLES = Path(__file__).with_name("round2-results")
BLUE, GREEN, INK = "#3c6fa5", "#008476", "#173452"
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "vision-r2-20261223",
                     "font.family": ["Microsoft YaHei", "DejaVu Sans"], "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.edgecolor": "#ccdae2", "text.color": INK, "ytick.color": INK,
                     "xtick.color": "#466581", "ytick.major.size": 0, "xtick.major.size": 0})


def chart(folder, name, title, note, labels, series, digits=2):
    fig, ax = plt.subplots(figsize=(10.5, 2 + .77 * len(labels)))
    fig.subplots_adjust(left=.245, right=.925, top=.73, bottom=.11)
    fig.text(.035, .91, title, fontsize=16, weight="bold")
    fig.text(.035, .825, note, fontsize=10, color="#475f79")
    ax.set_axisbelow(True)
    y = np.arange(len(labels))
    for i, (legend, values) in enumerate(series.items()):
        bars = ax.barh(y + (i - .5) * .33, values, height=.285, color=[BLUE, GREEN][i], label=legend)
        ax.bar_label(bars, fmt=f"%.{digits}f", padding=5, fontsize=10)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(v) for v in series.values()) * 1.2)
    ax.grid(axis="x", color="#e5edf2")
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, .985), fontsize=10)
    fig.savefig(folder / f"vision-r2-{name}.svg", metadata={"Date": None})
    plt.close(fig)


def publish(base, language):
    def tr(zh, en):
        return zh if language == "zh" else en

    docs = base / language / "maomi_runtime"
    folder = docs / "images"
    for path in TABLES.glob("*.csv"):
        shutil.copyfile(path, docs / "data" / ("vision-r2-" + path.name))
    ab = pd.read_csv(TABLES / "ab.csv")
    qos = ab[ab.test.isin(["final-mix", "qos-mix8-ab", "qos-all-ab"])]
    chart(folder, "qos", tr("Windows 混合核上的调度差异", "Windows scheduling on hybrid cores"),
          tr("i5-13600KF · 每秒完整检测图片数 · 8 许可每轮 50 张，其余每轮 100 张 · 三轮中位数",
             "i5-13600KF · Images/s · 50 images at 8 permits, 100 otherwise · Median of three runs"),
          [tr("6P+2E · 4 许可", "6P+2E · 4 permits"), tr("6P+2E · 8 许可", "6P+2E · 8 permits"),
           tr("全部 · 1 会话", "All CPUs · 1 session"), tr("全部 · 4 会话", "All CPUs · 4 sessions")],
          {tr("系统策略", "OS policy"): qos[qos.build == "base"].fps,
           "High QoS": qos[qos.build == "current"].fps})
    amd = ab[ab.test.str.startswith("linux/")]
    chart(folder, "amd", tr("AMD 四核卷积内核对照", "Convolution trials on four AMD cores"),
          tr("Ryzen 7 8745H · 200 张 JPEG 到框 · 张/秒 · 每一对独立交替运行三轮",
             "Ryzen 7 8745H · 200 JPEGs to boxes · Images/s · Three alternating runs per pair"),
          [tr("AVX2 → 512 · 1 会话", "AVX2 → 512 · 1 session"), tr("AVX2 → 512 · 4 会话", "AVX2 → 512 · 4 sessions"),
           tr("6 → 10 像素 · 1 会话", "6 → 10 px · 1 session"), tr("6 → 10 像素 · 4 会话", "6 → 10 px · 4 sessions")],
          {tr("对照", "Baseline"): amd[amd.build == "base"].fps,
           tr("候选", "Candidate"): amd[amd.build == "current"].fps})
    quality = pd.read_csv(TABLES / "quality.csv")
    subset = quality[quality.images == 4900]
    chart(folder, "quality", tr("排除 100 张校准图后的 COCO 精度", "COCO accuracy after excluding calibration images"),
          tr("4,900 张留出图 · FP32 为原生 C#，两项 INT8 均为 ORT CPU 实验",
             "4,900 held-out images · Native C# FP32 and two experimental ORT CPU INT8 graphs"),
          ["C# FP32", "ORT QDQ", tr("ORT QDQ · 浮点检测头", "ORT QDQ · FP32 head")],
          {"AP": subset.AP, "AP small": subset.APsmall}, 5)
    http = pd.read_csv(TABLES / "http.csv")
    group = http[http["mode"] == "http"].groupby(["host", "concurrency"]).goodput.median()
    chart(folder, "http", tr("四会话 HTTP 图片检测", "HTTP detection with four sessions"),
          tr("固定四核 · 每档 100 张不同图片 × 3 轮 · 完整读取的成功响应数/秒",
             "Four cores · 100 distinct images per run · Three runs · Successful responses/s"),
          [tr(f"{n} 并发", f"{n} in flight") for n in group["win"].index],
          {"Intel Windows": group["win"], "AMD Linux": group["amd"]})
    cap = pd.read_csv(TABLES / "capacity.csv")
    chart(folder, "capacity", tr("每路检测 5 FPS 的同步回放容量", "Synchronous streams at five detections per second"),
          tr("AMD 四核 · 每路输入 30 FPS · 每档 3 × 30 秒 · 1440p 和 2160p 的 RGB 输出上限为 1080p",
             "Four AMD cores · 30 FPS input · 3 × 30 s · RGB capped at 1080p for 1440p and 2160p"),
          ["720p", "1080p", "1440p", "2160p"],
          {tr("通过路数", "Passed"): cap[cap.passed].streams, tr("相邻失败路数", "Failed"): cap[~cap.passed].streams}, 0)
    soak = pd.read_csv(TABLES / "soak.csv")
    chart(folder, "soak", tr("十分钟回放的发送到结果延迟", "Send-to-result latency over ten minutes"),
          tr("毫秒 · 同机 TCP · Windows 单路 30 FPS · AMD 九路各 5 FPS，按各分位最慢一路取值",
             "Milliseconds · Loopback TCP · Windows 1 × 30 FPS · AMD 9 × 5 FPS, worst stream per percentile"),
          ["Windows · 03", "Windows · 04", "AMD · 03 × 9"],
          {f"P{q}": soak.groupby("test", sort=False)[f"sent_to_output_ms_p{q}"].max() for q in [95, 99]}, 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("docs", type=Path)
    args = parser.parse_args()
    for lang in ["zh", "en"]:
        publish(args.docs, lang)
