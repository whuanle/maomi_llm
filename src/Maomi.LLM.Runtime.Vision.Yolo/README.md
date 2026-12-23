# Maomi.LLM.Runtime.Vision.Yolo

纯 C# CPU YOLO 目标检测运行时。它只读取已经转换好的 ONNX 包；不下载权重，也不直接读取 Ultralytics `.pt`、PyTorch 或 ONNX Runtime 依赖。核心包保持 Native AOT 兼容；需要更快的 CPU-only JIT 图执行器时，可显式选择隔离包 [`Maomi.LLM.Runtime.Vision.Yolo.OnnxRuntime`](../Maomi.LLM.Runtime.Vision.Yolo.OnnxRuntime/README.md)。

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
- 支持的 x64 CPU 上默认启用 FP32 accumulation、FMA/AVX2 和最多 4 个图内执行许可。CPU 与会话并发仍受共享预算控制。
- 核心包没有 CUDA、DirectML 或 TensorRT 后端。可选 ONNX Runtime 包也只提供 CPUExecutionProvider，且不兼容 Native AOT。

## 验证范围

包面向 .NET 8–11，已验证 Windows x64 JIT、四框架纯 PackageReference consumer 和 win-x64 Native AOT consumer。真实 YOLOv8n static 640 FP32 opset-17 图已用 Ultralytics `bus.png`、`zidane.png` 完成重复结果与 Python ONNX 输出对比。旧约 `600–670 ms/image` 是 managed strict FP32 路径；`AllowFp32Accumulation=false` 关闭了现有 FP32 FMA/AVX2 partitions，而预处理和 NMS 仅为毫秒级。当前 managed fast path 在 `MaxCpuConcurrency=4` 时的 ONNX 约 `90 ms`、完整 `Detect` 约 `90–100 ms`、2 个独立 session 约 `18 ops/s` aggregate，仍达不到稳定 25–30 FPS 640×640 视频吞吐。

可选 JIT 包 `Maomi.LLM.Runtime.Vision.Yolo.OnnxRuntime` 使用 `Microsoft.ML.OnnxRuntime` 1.23.2 和 `CPUExecutionProvider`，共享本包的契约、预处理与后处理。最终同机报告中 bus/zidane 的 `Detect` mean 为 `25.0491` / `24.783795 ms`，serial 为约 `39.88` / `40.55 ops/s`，2 workers 为约 `55.44` / `57.47 ops/s`；所有 98 次检查逐次对照冻结 manifest。该结果仅是 CPU baseline：本机 PyTorch 为 `2.6.0+cpu`，RTX 4060 Ti 未使用，不能据此声称 CPU/GPU 等价，也不代表 CUDA、DirectML 或 TensorRT support。

YOLO11n 训练权重、Linux、macOS、FP16、INT8、动态 shape、YOLOv10 end-to-end、segmentation、pose、OBB、classification 不作未实测承诺。

转换契约见 [YOLO 设计文档](../../docs/models/yolo-detection-support.md)，工具参数见 [model-export README](../../tools/model-export/README.md)。
