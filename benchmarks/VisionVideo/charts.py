"""Build bilingual figures using the published per-run CSVs."""
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

tables = Path(__file__).parent / "results"
ink, gray, blue, green, orange = "#152d46", "#577089", "#2464ac", "#008579", "#c75a29"
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "maomi-vision-video-20261223",
                     "font.family": ["Microsoft YaHei", "DejaVu Sans"], "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.edgecolor": "#cfdbe4", "text.color": ink, "xtick.color": gray,
                     "ytick.color": ink, "axes.labelcolor": gray, "xtick.major.size": 0,
                     "ytick.major.size": 0, "axes.unicode_minus": False})


def read(name):
    with (tables / name).open(encoding="utf8") as file:
        return list(csv.DictReader(file))


def plot(title, subtitle, left=.11):
    fig, ax = plt.subplots(figsize=(10.6, 4.6))
    fig.subplots_adjust(left=left, right=.95, bottom=.16, top=.73)
    fig.text(.033, .925, title, size=16, weight="bold")
    fig.text(.033, .85, subtitle, size=10, color=gray)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, suffix):
    fig.savefig(tables / f"video-{suffix}-{lang}.svg", format="svg", metadata={"Date": None})
    plt.close(fig)


def value(rows, field):
    return median(float(r[field]) for r in rows)


def render():
    def t(zh, en):
        return zh if lang == "zh" else en

    cameras = read("cameras.csv")
    reference = read("reference.csv")
    engines = ["pyav-openvino", "pyav-ort", "ultralytics"]
    values = [value([r for r in cameras if r["suite"] == "offline-w4" and
                    r["target"] == "0" and r["build"] == build], "output_fps") for build in ["w4", "base"]]
    values.extend(value([r for r in reference if r["engine"] == engine], "fps") for engine in engines)
    labels = [t("Maomi 优化后", "Maomi optimized"), t("Maomi 基线", "Maomi baseline"),
              "PyAV + OpenVINO", "PyAV + ORT", "OpenCV + Ultralytics"]
    order = sorted(range(len(values)), key=lambda i: -values[i])
    fig, ax = plot(t("从 1080p 文件到检测框", "1080p file to detection boxes"),
                   t("i5-13600KF · 四个性能核 · YOLOv8n 640 · 每轮 180 帧，三轮 FPS 中位数",
                     "i5-13600KF · 4 P-cores · YOLOv8n 640 · 180 frames per run · median FPS of three runs"), .244)
    bars = ax.barh([labels[i] for i in order], [values[i] for i in order],
                   color=[green if i == 0 else gray if i == 1 else blue for i in order], height=.58)
    ax.invert_yaxis()
    ax.bar_label(bars, fmt="%.2f", padding=7)
    ax.set_xlim(0, max(values) * 1.16)
    ax.grid(axis="x", color="#e7edf1")
    save(fig, "fps")

    trials = [r for r in read("capacity.csv") if r["suite"] == "capacity-v4"]
    settings = [(1, 25), (2, 10), (4, 5), (8, 2), (16, 1)]
    groups = [[r for r in trials if int(r["cameras"]) == count and float(r["target"]) == target]
              for count, target in settings]
    fig, ax = plot(t("多路 RTSP 的输出速率与尾延迟", "Multi-stream RTSP throughput and tail latency"),
                   t("四个性能核 · 每路输入 1080p 30 FPS · 8 秒短测，三轮中位数 · 横轴为路数 × 每路目标 FPS",
                     "4 P-cores · 1080p30 input per stream · three 8 s runs · streams × target FPS per stream"))
    x = list(range(len(settings)))
    ax.set_xticks(x, labels=[f"{count} × {rate}" for count, rate in settings])
    ax.set_ylabel(t("总输出 FPS", "Total output FPS"))
    ax.set_ylim(0, 30)
    ax.grid(axis="y", color="#e7edf1")
    ax.plot(x, [n * fps for n, fps in settings], linestyle="--", color=gray, label=t("目标总和", "Target sum"))
    ax.plot(x, [value(group, "total_fps") for group in groups], marker="o", lw=2, color=green,
            label=t("实际输出", "Measured output"))
    right = ax.twinx()
    right.plot(x, [value(group, "latency_p95") for group in groups], marker="o", lw=2,
               color=orange, label=t("最慢一路发送至输出 P95", "Worst camera send-to-result P95"))
    right.set_ylabel("ms")
    right.set_ylim(bottom=0)
    fig.subplots_adjust(right=.9)
    handles = ax.get_lines() + right.get_lines()
    ax.legend(handles, [line.get_label() for line in handles], ncol=3, loc="lower center",
              bbox_to_anchor=(.5, 1), frameon=False, fontsize=10)
    save(fig, "capacity")

    row, = [r for r in cameras if r["suite"] == "amd-30" and float(r["seconds"]) > 590]
    count = f"{int(row['output']):,}"
    fig, ax = plot(t("十分钟 RTSP 检测的延迟分布", "RTSP latency over ten minutes"),
                   t(f"Ryzen 7 8745H · 四个物理核 · 1080p 30 FPS · 队列 4 · 共 {count} 个输出，毫秒",
                     f"Ryzen 7 8745H · 4 cores · 1080p 30 FPS · queue 4 · {count} outputs, ms"))
    for field, label, color in [
            ("sent_to_output_ms", t("发送至结果", "Replay send to result"), green),
            ("age_ms", t("RGB 就绪至结果", "RGB ready to result"), blue),
            ("queue_ms", t("队列等待", "Queue wait"), orange)]:
        values = [float(row[f"{field}_p{i}"]) for i in (50, 95, 99)]
        ax.plot(range(3), values, marker="o", lw=2, color=color, label=label)
        for i, v in enumerate(values):
            ax.annotate(f"{v:.2f}", (i, v), xytext=(0, 8), textcoords="offset points", ha="center")
    ax.set_xticks(range(3), labels=["P50", "P95", "P99"])
    ax.set_ylim(-3, 80)
    ax.grid(axis="y", color="#e7edf1")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, 1), frameon=False, fontsize=10)
    save(fig, "latency")


for lang in ("zh", "en"):
    render()
