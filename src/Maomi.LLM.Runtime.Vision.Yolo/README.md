# Maomi.LLM.Runtime.Vision.Yolo

纯 C# CPU YOLO 目标检测运行时。它只读取已经转换好的 ONNX 包；不下载权重，也不直接读取 Ultralytics `.pt`、PyTorch 或 ONNX Runtime 依赖。默认 CPU 策略使用 AVX2/FMA 的 FP32 accumulation 和图内并行，在当前 Windows x64 环境约 `10–11 ops/s`；这不是 CUDA/TensorRT 速度。

## 使用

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
- 支持的 x64 CPU 上默认启用 FP32 accumulation、FMA/AVX2 和最多 4 个图内执行许可。CPU/GPU/会话并发仍受共享预算控制。

## 验证范围

包面向 .NET 8–11，已验证 Windows x64 JIT、四框架纯 PackageReference consumer 和 win-x64 Native AOT consumer。真实 YOLOv8n static 640 FP32 opset-17 图已用 Ultralytics `bus.png`、`zidane.png` 完成重复结果与 Python ONNX 输出对比。Intel i5-13600KF 上，修复前 strict path ONNX 单张约 `662–665 ms`；当前完整 managed fast-path 基准在 4 CPU 许可时 ONNX 约 `90 ms`，单 session 串行约 `10.6 ops/s`，2 个独立 session 约 `18 ops/s`。独立 ONNX Runtime CPU 可比基线为 4/8 线程约 `23/20 ms`，仅说明执行器差距，不代表本包依赖 ONNX Runtime。稳定 25–30 FPS 需要使用独立高速后端或 GPU/TensorRT；YOLO11n、Linux、macOS 和其它模型变体不作未实测承诺。

转换契约见 [YOLO 设计文档](../../../docs/models/yolo-detection-support.md)，工具参数见 [model-export README](../../../tools/model-export/README.md)。
