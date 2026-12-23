"""Render bilingual, self-contained SVG figures from the checked measurement tables."""
import argparse
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


parser = argparse.ArgumentParser()
parser.add_argument("docs", type=Path, help="Documentation repository containing zh/ and en/")
args = parser.parse_args()
tables = Path(__file__).parent / "results"
ink, gray, blue, green, orange = "#152d46", "#577089", "#2464ac", "#008579", "#c75a29"
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "maomi-vision-20261223",
                     "font.family": ["Microsoft YaHei", "DejaVu Sans"], "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.edgecolor": "#cfdbe4", "axes.titlecolor": ink, "text.color": ink,
                     "xtick.color": gray, "ytick.color": ink, "axes.labelcolor": gray,
                     "xtick.major.size": 0, "ytick.major.size": 0, "axes.unicode_minus": False})


def translate(zh, en):
    return zh if language == "zh" else en


def start(title, subtitle, height=4.6):
    fig, ax = plt.subplots(figsize=(10.6, height))
    fig.subplots_adjust(left=.205, right=.93, bottom=.15, top=1 - .96 / height)
    fig.text(.033, 1 - .32 / height, title, size=16, weight="bold")
    fig.text(.033, 1 - .64 / height, subtitle, size=10, color=gray)
    ax.set_axisbelow(True)
    return fig, ax


def finish(fig, name):
    fig.savefig(images / f"vision-{name}.svg", format="svg", metadata={"Date": None})
    plt.close(fig)


def bars(name, title, sub, labels, values, colors, digits=2):
    fig, ax = start(title, sub, max(3.4, len(labels) * .47 + 1.6))
    rects = ax.barh(labels, values, color=colors, height=.58)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.18)
    ax.grid(axis="x", color="#e7edf1")
    ax.bar_label(rects, fmt=f"%.{digits}f", padding=7, fontsize=11)
    finish(fig, name)


def lines(name, title, sub, x, series, axis_label, scale=None):
    fig, ax = start(title, sub)
    fig.subplots_adjust(left=.10, right=.955, bottom=.19, top=.74)
    for (label, values), color in zip(series.items(), [blue, green, orange, gray]):
        ax.plot(x, values, marker="o" if len(x) < 20 else None, color=color, lw=2, label=label)
    if len(x) < 20:
        ax.set_xticks(x)
    if scale:
        ax.set_xscale(scale, base=2)
        ax.set_xticks(x, labels=[str(i) for i in x])
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.grid(axis="y", color="#e7edf1")
    ax.set_xlabel(axis_label, labelpad=8)
    ax.legend(frameon=False, ncol=len(series), loc="lower center", bbox_to_anchor=(.5, 1), fontsize=10)
    finish(fig, name)


def pipeline(name, title, subtitle, rows):
    fig, ax = start(title, subtitle, height=3.45)
    fig.subplots_adjust(left=.04, right=.96, bottom=.07, top=.73)
    ax.set_axis_off()
    for index, (label, stages) in enumerate(rows):
        y = .76 - index * .48
        color = blue if index == 0 else green
        ax.text(.0, y, label, size=11, weight="bold", va="center", color=color)
        for i, stage in enumerate(stages):
            x = .205 + i * .24
            ax.text(x, y, stage, va="center", ha="center", fontsize=10,
                    bbox=dict(boxstyle="round,pad=.65", fc="#edf4f8", ec="none"))
            if i:
                ax.annotate("", (x - .088, y), (x - .155, y),
                            arrowprops=dict(arrowstyle="->", color=color, lw=1.4))
    finish(fig, name)


def render():
    pipeline("buffers", translate("从解码像素到模型输入", "From decoded pixels to the model input"),
             translate("1920 × 1080 RGB24 输入 · 640 × 640 FP32 · 数值为缓冲区容量",
                       "1920 × 1080 RGB24 input · 640 × 640 FP32 · buffer sizes"),
             [(translate("分步", "Separate"), ["RGB24\n5.93 MiB", "Resize + pad\n1.17 MiB", "RGB → FP32", "NCHW\n4.69 MiB"]),
              (translate("融合", "Fused"), ["RGB24\n5.93 MiB", translate("行缓冲", "Row buffers"), "Resize + scale", "NCHW\n4.69 MiB"])])
    pipeline("video-flow", translate("按显示时间采样，随后转换像素", "Sample by presentation time before conversion"),
             translate("保留参考帧解码依赖 · 画面所有权随队列转移", "Preserve decode dependencies · transfer frame ownership through the queue"),
             [(translate("选中", "Selected"), ["FFmpeg", "PTS", "RGB24 + queue", "YOLO + NMS"]),
              (translate("跳过", "Skipped"), ["FFmpeg", "PTS", translate("释放引用", "Unref frame"), translate("继续读取", "Read next")])])
    quality = pd.read_csv(tables / "quality.csv").set_index("run")
    jpeg = pd.read_csv(tables / "detection.csv").query("suite == 'jpeg-final'").groupby("engine").fps.median()
    fig, ax = start(translate("JPEG 解码缩放对检测的影响", "Native JPEG scaling and detection quality"),
                    translate("500 张 2 倍放大照片 · AMD 四核 · 四会话 · 横轴为完整检测张/秒，纵轴为 COCO AP",
                              "500 enlarged images · AMD 4 cores · 4 sessions · full detections/s and COCO AP"))
    fig.subplots_adjust(left=.11, right=.96, bottom=.16)
    for key, color, label in [("turbo", blue, translate("完整解码", "Full decode")),
                              ("scaled", orange, translate("原生缩放", "Native scaling"))]:
        fps = jpeg[key]
        ap = quality.loc[f"jpeg-final/{key}-0", "AP"]
        ax.scatter(fps, ap, s=100, c=color)
        ax.annotate(f"{label}  {fps:.2f} / {ap:.5f}", (fps, ap), xytext=(0, 16),
                    textcoords="offset points", ha="center", color=color)
    ax.set(xlim=(54.5, 58.1), ylim=(.39, .394))
    ax.grid(color="#e7edf1")
    finish(fig, "jpeg-ap")

    capacity = pd.read_csv(video_data / "sustained-points.csv")
    heights = [720, 1080, 1440, 2160]
    passed = capacity[capacity.passed].set_index("height").loc[heights]
    failed = capacity[~capacity.passed].set_index("height").loc[heights]
    lines("live-capacity", translate("每路 5 FPS 时的多路检测容量", "Camera capacity at five detections per second"),
          translate("Ryzen 7 8745H · 四物理核 · 每档三轮，每轮 30 秒 · 纵轴为路数",
                    "Ryzen 7 8745H · 4 cores · 3 runs of 30 s per setting · number of cameras"),
          heights, {translate("最高通过路数", "Highest passing count"): passed.streams,
                    translate("相邻失败路数", "Adjacent failing count"): failed.streams},
          translate("输入高度（像素）", "Input height (pixels)"))
    soak = pd.read_csv(video_data / "multi-soak-minutes.csv")
    lines("multi-soak", translate("十分钟多路回放中最慢一路的延迟", "Worst-camera latency during a ten-minute replay"),
          translate("四核 · 1080p30 · 每路检测 5 FPS · 每分钟取各路发送到结果 P95 的最大值，毫秒",
                    "4 cores · 1080p30 · target 5 FPS per camera · highest send-to-output P95 each minute, ms"),
          list(range(1, 11)),
          {translate("Windows 4 路", "Windows, 4 streams"): soak[soak.suite == "soak-multi-win"].worst_p95_ms,
           translate("Linux 8 路", "Linux, 8 streams"): soak[soak.suite == "soak-multi-amd"].worst_p95_ms},
          translate("输出所在分钟", "Minute of delivery"))
    timeline = pd.read_csv(video_data / "win-final-timeline.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10.6, 5.2), sharex=True)
    fig.subplots_adjust(left=.105, right=.96, top=.81, bottom=.15, hspace=.42)
    fig.text(.033, .93, translate("1080p 实时检测的逐秒波动", "Second-by-second variation at 1080p"),
             fontsize=16, weight="bold")
    fig.text(.033, .87, translate("Windows 四个性能核 · 30 FPS · 队列 4 · 按媒体时间逐秒分组",
                                 "Windows, 4 P-cores · 30 FPS · queue 4 · grouped by media time"), color=gray)
    for ax, field, label, color in zip(axes, ["p95_ms", "dropped"],
            translate(["发送到结果 P95（ms）", "未交付（帧）"], ["Send-to-output P95 (ms)", "Missing frames"]),
            [green, orange]):
        ax.set_title(label, fontsize=10, loc="left")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e7edf1")
        ax.plot(timeline.second, timeline[field], color=color, lw=1.25)
        ax.set_xlim(0, 600)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(4))
    axes[-1].set_xlabel(translate("经过时间（秒）", "Elapsed time (s)"))
    finish(fig, "live-timeline")
    raw = pd.read_csv(tables / "raw.csv").groupby("engine").fps_run.median().sort_values(ascending=False)
    labels = {"accept": "Maomi C#", "ort-accept": "ORT .NET", "ort": "ORT Python", "openvino": "OpenVINO",
              "pytorch": "PyTorch", "ncnn": "NCNN", "opencv": "OpenCV DNN"}
    bars("raw", translate("相同张量到 YOLOv8n 原始输出", "YOLOv8n inference on identical tensors"),
         translate("i5-13600KF · 固定四个性能核 · FP32 · 每轮 100 张，三轮中位数，张/秒",
                   "i5-13600KF · 4 P-cores · FP32 · 100 images per run · median of 3 runs, images/s"),
         [labels[k] for k in raw.index], raw.values, [green if k == "accept" else blue for k in raw.index])
    detection = pd.read_csv(tables / "detection.csv")
    intel = detection.query("suite == 'win-release' and workers == 1 and engine == 'managed'").median(numeric_only=True)
    bars("phases", translate("一张 JPEG 的各阶段耗时", "Time by detection stage"),
         translate("i5-13600KF · 四个性能核 · 单会话 · 每阶段的中位数，毫秒", "i5-13600KF · 4 P-cores · one session · median per stage, ms"),
         translate(["JPEG 解码", "缩放与张量", "模型推理", "后处理与坐标"], ["JPEG decode", "Resize and NCHW", "Inference", "NMS and restore"]),
         [intel[field] for field in ["decode_ms", "pre_ms", "infer_ms", "post_ms"]], [blue, green, blue, green], 3)
    web = pd.read_csv(tables / "http.csv").query("suite == 'http-verified' and slots > 0")
    group = web.groupby(["slots", "concurrency"]).median(numeric_only=True)
    levels = [1, 2, 4, 8, 16, 32]
    lines("http", translate("并发请求与成功吞吐", "HTTP goodput by client concurrency"),
          translate("Ryzen 7 8745H · 四个物理核 · 请求发送到读完响应，张/秒", "Ryzen 7 8745H · 4 cores · send through complete response, images/s"),
          levels, {translate(f"{n} 个会话", f"{n} session" if n == 1 else f"{n} sessions"): group.loc[n].goodput
                   for n in [1, 2, 4]}, translate("同时请求数", "Concurrent requests"), "log")
    lines("latency", translate("四个会话下的 HTTP 延迟", "HTTP latency with four sessions"),
          translate("Ryzen 7 8745H · 四核 · 每轮 100 次请求，三轮分位数的中位数，毫秒",
                    "Ryzen 7 8745H · 4 cores · median of 3 per-run percentiles, ms"),
          levels, {name.upper(): group.loc[4][name] for name in ["p50", "p95", "p99"]},
          translate("同时请求数", "Concurrent requests"), "log")
    layers = pd.read_csv(tables / "layers.csv").query("threads == 1 and budget_mib == 512")
    top = layers.nlargest(9, "wall_ms")
    bars("layers", translate("耗时最高的九个执行步骤", "Nine slowest execution steps"),
         translate("i5-13600KF · 单线程诊断 · 每层九次测量的中位数，毫秒",
                   "i5-13600KF · single thread · median of nine measurements per step, ms"),
         top.name.astype(str).tolist(), top.wall_ms.to_numpy(), blue, 3)
    memory = pd.read_csv(tables / "rtsp-memory.csv")
    seconds = memory.seconds.to_numpy()
    lines("memory", translate("1080p 连续检测十分钟的工作集", "Working set during ten minutes of 1080p detection"),
          translate("i5-13600KF · 四个性能核 · 25 FPS 采样 · 队列 1 · MiB", "i5-13600KF · 4 P-cores · target 25 FPS · queue 1 · MiB"),
          seconds, {translate("工作集", "Working set"): memory.working_set / 2**20,
                    translate("进程私有字节", "Private bytes"): memory.private_bytes / 2**20},
          translate("经过时间（秒）", "Elapsed time (s)"))
    lines("cpu", translate("摄像头处理进程的 CPU 占用", "CPU usage during 1080p detection"),
          translate("四核合计为 100% · 相邻采样点 CPU 增量 ÷ 墙钟增量 ÷ 4", "100% = four cores · interval CPU time / wall time / 4"),
          seconds[1:], {translate("四核利用率（%）", "CPU budget (%)"): np.diff(memory.cpu_ms) / np.diff(seconds) / 40},
          translate("经过时间（秒）", "Elapsed time (s)"))


for language in ["zh", "en"]:
    docs = args.docs / language / "maomi_runtime"
    images = docs / "images"
    images.mkdir(exist_ok=True)
    (docs / "data").mkdir(exist_ok=True)
    for source in tables.glob("*.csv"):
        shutil.copyfile(source, docs / "data" / ("vision-" + source.name))
    image_data = tables.parents[1] / "Maomi.LLM.Image.Benchmarks" / "vision-2026-12-23"
    video_data = tables.parents[1] / "VisionVideo" / "results"
    for name in ["jpeg-decode", "image-sizes", "image-workers"]:
        shutil.copyfile(image_data / (name + ".svg"), images / f"vision-{name}.svg")
    for name in ["summary", "sizes", "scaled-quality"]:
        shutil.copyfile(image_data / (name + ".csv"), docs / "data" / f"vision-image-{name}.csv")
    for name in ["fps", "latency", "capacity"]:
        shutil.copyfile(video_data / f"video-{name}-{language}.svg", images / f"vision-video-{name}.svg")
    for name in ["cameras", "capacity", "quality", "reference", "yuv", "amd-30-timeline",
                 "win-final-timeline", "points", "parity", "sustained-points", "sustained-runs", "sustained-cameras",
                 "cpu-sweep-cameras", "cpu-sweep-points", "multi-soak-cameras", "multi-soak-runs",
                 "multi-soak-minutes"]:
        shutil.copyfile(video_data / (name + ".csv"), docs / "data" / f"vision-video-{name}.csv")
    render()
