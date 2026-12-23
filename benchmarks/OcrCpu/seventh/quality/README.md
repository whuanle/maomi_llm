# PP-OCRv4 FP32 行识别的双向旋转复核

已知文本框且可能有侧转文字时，可对单行 RGB 裁剪调用 `reader.RecognizeWithRotation48x320(image, cancellationToken)`。调用期间独占识别会话，最多执行三次推理。原来的识别入口保持不变。横排裁剪超过 320∶48 的宽高比时压缩到 320×48，避免截掉尾部。这与第六轮的 `LineFit.Prepare` 一致。该策略不会校正倒置文字，也不能把逐字直立的竖排中文重排为横排。

当裁剪宽度至少 4 像素、高度至少为宽度的 1.2 倍，且原识别为空或平均置信度低于 0.70 时，分别逆时针、顺时针旋转 90° 复读。空串置信度记为 0。候选置信度须达到 0.55 且至少提升 0.02，去掉首尾空白后至少两个 Unicode 码点，且最多比原文短一个码点。在合格候选中选取 `置信度 + 0.017 × min(6, 码点数)` 最高者，平分时取逆时针。均不合格则保留原结果。

## 离线筛选

沿用[第六轮](../../sixth/README.md)的标注水平外接框，RCTW-17 取自 220 张训练图，Total-Text 有 297 张测试图带镜像标注，分别计入 1,124 和 2,120 个裁剪。所有候选均由裁剪像素生成，不读取标注内容或标注方向。按源图片分组，将 `SHA256("ocr7/{dataset}/{page}")` 的前 8 位十六进制数模 3 为 0 的组用于开发，其他组留出。开发集 915 个裁剪，每种策略遍历 27 组阈值，要求完全匹配数至少持平，优先最小化总编辑距离，再比较完全匹配数和调用次数。

| 留出集，2,329 个裁剪 | CER | 完全匹配率 | 错转对 | 对转错 | 额外推理 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始结果 | 21.231% | 61.36% | 0 | 0 | 0 |
| 双向旋转 | 15.941% | 65.39% | 94 | 0 | 442 |
| 竖排逐字重排 | 19.775% | 62.17% | 19 | 0 | 153 |
| 按边缘主轴纠偏 | 19.880% | 62.64% | 36 | 6 | 232 |
| 合并全部候选 | 15.270% | 66.38% | 123 | 6 | 863 |

CER 按原始字符串计算，分母为 12,364 个标注字符。双向旋转使 RCTW-17 留出组 CER 从 23.051% 降到 14.176%，Total-Text 从 20.305% 降到 16.840%。两组共 221 个裁剪触发重试，158 个采纳了旋转结果。推理调用增加 18.98%，C# 入口已与离线预测逐项对照。全量单核每秒处理的裁剪数在两套数据上分别从 124.13 降至 97.31、135.29 降至 117.48，P95 从 11.12 升至 23.39 ms、10.60 升至 18.18 ms。合并全部候选还能多修正 29 个裁剪，但多用 421 次推理且使 6 个原本正确的裁剪出错，因此只把双向旋转作为可选入口。策略取舍参考了留出结果，仍需其他独立数据验证。这些数字只描述给定标注框时的识别表现，不能推断整页检测效果或官方排名。

## 复现

在工作树根目录执行。准备第六轮的 `G:/ocr-six/{rctw,total}/lines.jsonl`、对应图片、`runs/crop-maomi-0/rows.jsonl`、Runner 和权重。使用安装了 `numpy`、`opencv-python`、`psutil` 的 Python 和 .NET 11 SDK。首次运行使用空的 `G:/ocr-seven/quality` 目录。复算已有结果时跳过生成图片和推理，直接执行 `probe.py score` 和 `compare.py`。

```powershell
$b = 'benchmarks/OcrCpu/seventh'
$q = "$b/quality"
$a = 'artifacts/ocr-cpu'
$o = 'G:/ocr-seven/quality'
python -B "$q/test_probe.py"
python -B "$q/probe.py" prepare
dotnet "$a/f5addr/Runner.dll" crop "$o/candidates.jsonl" test "$o/crop" "$a/models/v4.gguf" "$a/models/det.onnx" 4 True v4
python -B "$q/probe.py" score

dotnet build "$q/Rotation/Rotation.csproj" -c Release -f net11.0 -o G:/ocr-seven/rotation-bin
dotnet G:/ocr-seven/rotation-bin/Rotation.dll test
python -B "$b/bench.py" rotation
```

- `prepare` 核对 SHA-256 并生成 1,712 个候选图。离线阶段一次性推理全部候选，`score` 仅按实际策略计入相应调用。产物为 `policy.json`、`development.csv`、`quality.csv` 和全部候选策略的 `decisions.csv`。
- `bench.py rotation` 在 Windows 上固定逻辑 CPU 2，串行交替比较两种入口，每组 3 轮，使用全部 3,244 个计时裁剪。每轮输入按相同种子重排，建模、预热、摘要检查和图片解码均在计时外，计时包含行适配、旋转、推理与候选选择。吞吐单位为原始裁剪数每秒，重试不会增加分子。峰值工作集含预先解码的所有图片，分配量限于计时线程。
- 该命令最后自动运行 `python -B "$q/compare.py" --rounds 3`，核对配对清单、模型摘要和逐行输出。文本及推理调用次数须与离线策略一致，平均置信度允许绝对偏差 1e-5。结果见 `native-quality.csv` 和 `native-timing.csv`。它会复用已有的单轮结果，修改代码后应使用全新计时目录。
