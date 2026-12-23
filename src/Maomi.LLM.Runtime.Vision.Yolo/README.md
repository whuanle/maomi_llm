# Maomi.LLM.Runtime.Vision.Yolo

纯 C# CPU YOLO 目标检测运行时。它只读取已经转换好的 ONNX 包；不下载权重，也不直接读取 Ultralytics `.pt`、PyTorch 或 ONNX Runtime 依赖。核心包保持 Native AOT 兼容；需要使用 ONNX Runtime 的 CPU 后端时，可显式选择隔离包 [`Maomi.LLM.Runtime.Vision.Yolo.OnnxRuntime`](../Maomi.LLM.Runtime.Vision.Yolo.OnnxRuntime/README.md)。

## 使用

已有模型输入时，可调用 `session.DetectNchw(tensor, sourceWidth, sourceHeight)`。
输入必须是 640×640 的 RGB 单张 NCHW 张量，像素缩放到 [0, 1]，按长边等比缩放至
640 并居中留白（填充值 114/255）。传入原图宽高，检测框将还原到原图坐标。
会话复制一次输入，然后复用现有推理和后处理逻辑。不同的缩放算法可能产生不同检测框。
参见 [TurboJPEG 实测及调用示例](../../benchmarks/Maomi.LLM.Image.ModelBenchmarks/README.md)。

先用仓库内的离线转换工具处理调用方自有的本地 detection checkpoint：

```powershell
python tools/model-export/export_yolo_onnx.py --input C:\models\yolov8n.pt
```

生成目录固定包含：

```text
yolov8n-onnx/
├── yolov8n.onnx
├── labels.txt
└── meta.json
```

Runtime 加载时校验 ONNX 文件名、字节数、SHA-256、类别与 `labels.txt` 的一致性。模型只读一次，多个请求应使用独立会话：

```csharp
using Maomi.LLM.Runtime.Models.Vision.Yolo;

using var model = YoloRuntime.Load("models/yolov8n-onnx");
using var session = model.CreateSession();

byte[] rgb24 = ReadRgb24();
var image = new YoloImage(rgb24, width, height, stride: width * 3);
YoloBox[] boxes = session.Detect(in image, new YoloOptions
{
    ConfidenceThreshold = 0.25f,
    IouThreshold = 0.45f,
    MaxDetections = 300,
});
```

盒框返回原图左上角像素坐标。PNG/JPEG 文件、字节数组和流可通过可选包 `Maomi.LLM.Runtime.Vision.StbImageSharp` 解码，不属于核心运行时依赖。

## 首版契约

- 输入必须是固定 `[1,3,640,640]` FP32 NCHW，图必须为单一 FP32 输出。
- 输出支持 `[1,4+classes,N]`、`[1,N,4+classes]` 和带 objectness 的 `[1,5+classes,N]`、`[1,N,5+classes]` 检测布局。
- 坐标按 `center-x, center-y, width, height` 解码，再执行置信度筛选、类别独立 NMS，并还原到原图坐标。
- `meta.json` 必须声明 detection、静态 `640×640`、FP32、`nms=false`；YOLOv10 end-to-end `[1,K,6]`、proposal-major `[1,N,6]` 歧义布局、segmentation、pose、OBB、classification、动态 shape、FP16/INT8 均不支持。
- RGB24 图片宽高为 1–4096，有效数据上限 16 MiB；单次候选和 NMS 工作量均有上限。
- 预处理使用 Ultralytics 风格 ties-to-even letterbox、uint8 bilinear 和 `114/255` padding；坐标按理论 gain 还原并裁剪到原图。
- `YoloSession` 不允许重入。并发请求必须各自创建会话；模型关闭后，已有会话可继续运行到释放。
- `YoloRuntime.Load` 默认允许 FP32 累加，受控内存上限为 512 MiB，最多 4 个会话和 `min(4, Environment.ProcessorCount)` 个计算许可。`LoadShared` 使用调用方提供的 `MemoryBudget`，多个模型可共享这些上限。
- 核心包没有 CUDA、DirectML 或 TensorRT 后端。可选 ONNX Runtime 包也只提供 CPUExecutionProvider，且不兼容 Native AOT。

## YOLOv8n 执行计划和内存

加载器在 opset 17、80 类、输出 `[1,84,8400]` 的导出中逐项匹配图模板。63 对卷积权重和偏置的值可以变化，连接、算子属性、张量布局、锚点和步长等必须匹配。其余受支持的导出由通用 ONNX 图执行器处理。

默认加载时，专用卷积使用进程可用的指令集。具体选择取决于运行时与发布目标。

| 可用指令 | 专用卷积路径 |
|---|---|
| SSE2，缺少 AVX2 或 FMA | 每次计算 6 个像素的 8 个通道，分两次处理一个 16 通道权重块 |
| AVX2 和 FMA | 每次计算 6 个像素的 16 个通道 |
| AVX2、FMA 和 AVX-512F | 宽度能被 10 整除时，直接卷积每次计算 10 个像素的 16 个通道。Winograd 每次处理 6 个变换块的 16 个通道 |

在本次验证的 YOLOv8n 包上，每个专用会话预留 19,323,456 字节。加载时先检查首会话所需的空间，再尝试为 30 层 Winograd 共享权重额外预留 5,612,544 字节。展开成功时模型和首会话合计计费 46,161,059 字节，40 MiB 预算下采用直接卷积，合计 40,548,515 字节。进程工作集还包括运行时和解码器等开销。不同指令和卷积路径的 FP32 舍入会影响临界分数，精度复测见[默认 AOT 专项](../../benchmarks/Maomi.LLM.Yolo.KernelBenchmarks/AOT-ROUND2.md)。

Windows 10 构建 16299 及以上的专用推理进程可在加载模型前设置 `MAOMI_YOLO_WINDOWS_HIGH_QOS=1`。默认由系统调度。启用时，构造 `YoloModel` 会尝试关闭当前进程的执行速度节流，作用于宿主内所有任务。策略在模型释放后继续生效，直到进程退出或宿主重新设置。调用失败时沿用系统原有策略。

## 验证范围

在 Windows x64 和 Linux x64 上验证了 .NET 8–11 JIT 独立包，以及 .NET 11 Native AOT 默认与 x86-64-v3 构建。两端默认 AOT 使用 SSE2 专用计划。确认部署 CPU 支持 x86-64-v3 后，可通过 `-p:IlcInstructionSet=x86-64-v3` 发布，启用 AVX2 和 FMA。

2026-12-23 第一轮基准使用 .NET 11 Release JIT，COCO val2017 中的 1,000 张不同 JPEG，三轮单会话、四个物理核，从压缩字节到最终框。i5-13600KF 的四个性能核上 C# 为 54.58 张/秒，可选 Microsoft.ML.OnnxRuntime 1.23.2 CPU 为 38.43 张/秒。Ryzen 7 8745H 上分别为 44.62 和 29.79 张/秒。完整 5,000 张图的 C# COCO AP 为 0.367088。详细参数见[视觉基准](../../benchmarks/VisionCpu/README.md)和[内核报告](../../benchmarks/Maomi.LLM.Yolo.KernelBenchmarks/README.md)。

转换契约见 [YOLO 设计文档](../../docs/models/yolo-detection-support.md)，工具参数见 [model-export README](../../tools/model-export/README.md)。
