# 原生 JPEG 缩放对 YOLOv8n 与 PP-OCRv4 的影响

[PP-OCRv4 的 1×1 卷积输出展开与激活融合](OCR-POINTWISE-SWISH-20261221.md)比较 32 通道分块、AVX-512 与 AVX2 混合分块，以及满宽输入的复测结果。

[PP-OCRv4 的 3×3 逐通道卷积与激活融合](OCR-DEPTHWISE-SWISH-20261221.md)给出五层中间输出的逐位核对、分层计时及两机端到端结果，另列 AMD 8 路复测。

[PP-OCRv4 的 5×5 逐通道卷积](OCR-DEPTH-20261221.md)对比边界处理和重复窗口复用的收益，并列出单行、4 路、8 路及满宽输入的吞吐和延迟。

[PP-OCRv4 的 1×1 卷积重复列复用](OCR-PANELS-20261221.md)比较不同长度的文字行和无右侧补齐的满宽对照，列出实际省去的乘加量。

[PP-OCRv4 持续吞吐](OCR-STEADY-20261221.md)比较 5×5 逐通道卷积和 CTC 矩阵投影优化前后，单行、4 路和 8 路在首批之后连续三批的表现。

[PP-OCRv4 首批延迟](OCR-START-20261221.md)分别测量创建会话后的首次调用、首个完整批次和同一进程的第二批，核对两批的逐字符概率。

[PP-OCRv4 多核批量识别](OCR-BATCH-20261221.md)比较原单行接口和 1、2、4、8 路并行的吞吐、单行延迟与工作区占用。

PP-OCRv4 后续基准固定全尺寸解码，分别测量[卷积与 Clip 优化](OCR-CPU-20261221.md)、[激活算子融合](OCR-FUSION-20261221.md)和[1×1 卷积分块与权重预打包](OCR-POINTWISE-20261221.md)的速度与识别结果。

2026-12-21 · .NET 11.0.0 Release x64 · Windows 11 i5-13600KF · Ubuntu 26.04 Ryzen 7 8745H

**保留全尺寸解码作为默认值。** 大图 YOLO 可以按业务选择原生缩放。2560×2560 拼接图的端到端吞吐提高约 19%–23%，但部分小目标的检测结果改变。PP-OCRv4 文字行识别的吞吐变化在 −0.28% 到 +1.08% 之间，开启缩放的主要收益是降低大字行的内存分配。

## 实际推理性能

全尺寸与缩放两组均从内存里的 JPEG 压缩字节开始。YOLO 计时至检测框还原到原图坐标，OCR 计时至 CTC 输出文字。每个进程顺序处理，预热 4 次，整组样本测一遍。每台主机每组每个模式独立启动 4 次，交替先后顺序。吞吐和峰值工作集取各轮中位数。未计文件读取、模型加载和首次预热时间。峰值工作集取进程自启动以来的 `PeakWorkingSet64`，包括模型和预读数据。

| 主机 | 模型输入组 | 全尺寸 → 原生缩放（张或行/秒） | 变化 | 峰值工作集 MiB |
|---|---|---:|---:|---:|
| Intel | YOLO 原图 | 40.20 → 39.39 | −2.02% | 145.92 → 145.64 |
| Intel | YOLO 1280² | 33.80 → 37.31 | +10.40% | 152.93 → 146.44 |
| Intel | YOLO 2560² | 24.39 → 29.96 | +22.85% | 171.26 → 146.34 |
| AMD | YOLO 原图 | 31.41 → 31.15 | −0.82% | 174.37 → 174.77 |
| AMD | YOLO 1280² | 28.07 → 30.09 | +7.20% | 184.93 → 179.58 |
| AMD | YOLO 2560² | 21.16 → 25.26 | +19.39% | 199.18 → 172.61 |
| Intel | OCR 原始行 | 20.96 → 21.07 | +0.51% | 67.56 → 67.45 |
| Intel | OCR 大字行 | 21.01 → 20.95 | −0.28% | 82.68 → 69.80 |
| AMD | OCR 原始行 | 25.65 → 25.73 | +0.32% | 82.24 → 82.18 |
| AMD | OCR 大字行 | 25.28 → 25.55 | +1.08% | 94.74 → 86.66 |

每轮 500 个输入，分 5 组。两组配置、两台主机、各 4 轮共 80 个进程、8,000 次计时推理。原尺寸检测图均未触发原生降采样，吞吐差异需结合短测波动解读。全部 40 张拼接图触发降采样。Intel 2560² 的输入准备 P50 从 15.10 降到 9.31 ms，AMD 从 15.66 降到 9.04 ms。OCR 原始行仅 7/176 触发，合成大字行 158/158 触发。大字行每行托管分配约从 228,300 B 降到 23,300 B（约 −90%），但 JPEG 解码中位数原本只有 0.15 ms，整行识别约 39–47 ms。

## 识别质量

两个平台分别计算的下列分数一致。每轮独立评分，四轮结果未重复计入样本数。

### YOLOv8n

使用仓库权重、ONNX Runtime 1.23.2 CPU，4 个算子内线程，1 个算子间线程。两组使用相同的 RGB 640×640 NCHW 路径和 `DetectNchw`，复用会话的推理、类别内 NMS 和坐标还原。置信度阈值 0.25，NMS IoU 0.45，最多 300 框。按置信度从高到低匹配同图同类、尚未占用且 IoU ≥ 0.5 的最佳标注框，汇总 TP、FP、FN 后计算精确率、召回率和 F1。这是固定阈值对照，不能当作 COCO 官方 mAP。

| 组别 | TP | FP | FN | 精确率 | 召回率 | F1 |
|---|---:|---:|---:|---:|---:|---:|
| 126 张原图 | 457 → 457 | 140 → 140 | 472 → 472 | 76.55% → 76.55% | 49.19% → 49.19% | 59.90% → 59.90% |
| 32 张 1280² | 346 → 347 | 104 → 106 | 583 → 582 | 76.89% → 76.60% | 37.24% → 37.35% | 50.18% → 50.22% |
| 8 张 2560² | 182 → 183 | 54 → 61 | 747 → 746 | 77.12% → 75.00% | 19.59% → 19.70% | 31.24% → 31.20% |

1280² 组有 2 个原命中框丢失，3 个新增命中。2560² 组有 10 个原命中框丢失，11 个新增命中，误检增加 7 个。总体 F1 接近仍可能影响单个目标。对漏检或误检敏感的应用建议继续用全尺寸输入。

使用 [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) 标注。下载的归档有两张照片（编号 250、508）没有匹配文本，另有两份文本（656、659）没有同名照片。跳过未配对项，保留 126 张、929 个标注框。按文件名排序，将照片原尺寸居中放在 640×640 灰色格内，按 2×2 或 4×4 拼接，空位保留灰色，重新编码为质量 90 的 JPEG。框坐标按格子位置平移。三组重复使用同一批标注，拼接图用于测试缩小目标，不代表独立实拍的高分辨率场景。不同组之间的准确率差异不能归因于解码方式。

### PP-OCRv4 文字行识别

使用仓库 C# FP32 GGUF 识别模型。TurboJPEG 输出 RGB24，后续由 PP-OCRv4 执行原有的 320×48 输入预处理、推理和 CTC 解码。比较原始字符串，保留大小写、空白和标点。CER 为总编辑距离除以参考字符数。这里没有整页检测、裁行和版面分析。

| 组别 | 整行正确数 | 整行准确率 | 编辑距离 | CER |
|---|---:|---:|---:|---:|
| 176 条原始行 | 154 → 155 | 87.50% → 88.07% | 27 → 26 / 1,035 字符 | 2.61% → 2.51% |
| 158 条大字行 | 150 → 151 | 94.94% → 95.57% | 10 → 9 / 952 字符 | 1.05% → 0.95% |

原始行来自仓库已有的 `ocr-sequence/measurements/data` RGB 样本，校验源数据哈希后按原尺寸编码为 JPEG。大字行从 79 条不同参考文本各渲染 96 和 192 像素高两个版本，使用 Windows 微软雅黑，JPEG 质量 90。原始行仅 `Hello world` 去掉了多余的前导空格，大字行仅 `+86 138` 恢复了中间空格。样本较少且文字重复，无法推断识别准确率普遍提高。

## 接入

```csharp
// yoloSession 是已加载的 YOLOv8n 会话。每个并发请求独立复用张量和会话。
float[] tensor = new float[3 * 640 * 640];
var decoded = TurboJpegImageDecoder.DecodeToNchw(jpeg, tensor, 640, 640,
    useNativeScaling: true);
var boxes = yoloSession.DetectNchw(tensor, decoded.Layout.SourceWidth,
    decoded.Layout.SourceHeight);

// OCR 保留模型预处理，只有需要减少字行内存时才启用缩放。
var rgb = TurboJpegImageDecoder.DecodeForResize(jpeg, 320, 48, out bool scaled,
    useNativeScaling: true);
var line = new Maomi.LLM.Runtime.Models.Ocr.ImageView(rgb.Pixels.Span,
    rgb.Width, rgb.Height, rgb.StrideBytes, Maomi.LLM.Runtime.Models.Ocr.ImagePixelFormat.Rgb24);
var text = ocrSession.Run(in line).Text;
```

`DetectNchw` 要求 640×640、按长边等比缩放、允许放大、居中留白、填充值 114/255。不能把中间图宽高当作原图尺寸传入。旧的 `Detect(YoloImage)` 和模型默认设置均保持不变。此处两种模式比较的是同一套张量生成流程，未对比旧预处理器的插值舍入。

## 复测

使用已有 `rec-f32.gguf`、`yolov8n` 模型目录和带 `rows.tsv` 的 OCR 数据目录。将 [COCO128 压缩包](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) 解压到工作目录。Windows 示例从仓库根目录运行。

```powershell
$p = 'benchmarks/Maomi.LLM.Image.ModelBenchmarks'
$work = 'artifacts/image-benchmark/model-run'
dotnet publish $p -c Release -r win-x64 --self-contained false -o "$work/win"
New-Item -ItemType Directory -Force "$work/models" | Out-Null
Copy-Item artifacts/yolo-acceptance/yolov8n "$work/models/" -Recurse
Copy-Item artifacts/models/gguf/rec-f32.gguf "$work/models/"
& "$work/win/Maomi.LLM.Image.ModelBenchmarks.exe" prepare "$work/coco128" `
    artifacts/ocr-sequence/measurements/data "$work/images" "$env:WINDIR/Fonts/msyh.ttc"
Copy-Item "$p/measure.py","$p/score.py" $work
Push-Location $work
try { python measure.py; python score.py . } finally { Pop-Location }
```

Linux 使用 `-r linux-x64 --self-contained true` 发布到工作目录的 `linux` 子目录，复用 Windows 生成的 images、models 和脚本。复测脚本沿用此次 Windows = intel、Linux = amd 的文件名约定。单独计时可传入 `yolo <模型目录> <图像目录> scaled <报告路径>` 或 `ocr <GGUF路径> <图像目录> full <报告路径>`。

原始数据包中包含模型和输入文件 SHA-256 清单、参考标签、80 份预测与耗时 JSON、汇总表和测试日志。解压后执行 `python score.py .` 即可复算，无需安装推理引擎。模型、图片及运行库未打入结果包。
