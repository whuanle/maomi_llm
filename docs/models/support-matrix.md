# 当前支持矩阵

2026-12-20 新增 [Ultralytics YOLO 目标检测](yolo-detection-support.md)。本地 `.pt` 只由开发工具转换为固定 640×640 FP32 ONNX；Runtime 不下载模型、不加载 `.pt`，支持 raw RGB24、可选 PNG/JPEG、类别独立 NMS、独立会话和 Windows Web 接口。YOLOv8n 已用真实 bus/zidane 图片通过 Windows x64 JIT 重复稳定性及 Python/ONNX 输出对比；核心包的 net8/net9/net10/net11 PackageReference consumer、win-x64 Native AOT consumer、Web Native AOT 发布及完整 Web 集成测试已通过。

2026-12-21 扩展 [YOLO 视频与 RTSP](yolo-video-support.md) 到 `linux-x64`（glibc）。NuGet 同时携带已验证的 Windows DLL 与 Linux SO，并只在宿主 RID 发布对应五库和 manifest；不自编译 FFmpeg、不调用 CLI、不从网络或系统 `PATH` 加载。Ubuntu 26.04 x64 已通过 H.264/H.265 文件、60 帧 RTSP/TCP 重连、RGB/box parity、失败分类、取消、PackageReference JIT/AOT consumer 和 JIT/AOT paired benchmark。可选边界仍不包括 Linux ARM、musl、macOS、GPU/HW decode 和未单列验收的 Web Linux。

核心 `Maomi.LLM.Runtime.Vision.Yolo` 保持纯 C#、无 ONNX Runtime 依赖并兼容 Native AOT。原约 `600–670 ms/image` 是 managed strict FP32 路径：`AllowFp32Accumulation=false` 同时关闭现有 FP32 FMA/AVX2 graph partition，不是 YOLO 或预处理固有成本。当前 managed fast path 在 `MaxCpuConcurrency=4` 时的 ONNX 约 `90 ms`、完整 `Detect` 约 `90–100 ms`、2 sessions 约 `18 ops/s` aggregate；它仍未达到稳定 25–30 FPS 640×640 视频吞吐。

可选 `Maomi.LLM.Runtime.Vision.Yolo.OnnxRuntime` 是独立 CPU-only JIT 包，固定 `Microsoft.ML.OnnxRuntime` 1.23.2，共享 `Yolo` 契约与预处理/后处理；它明确不兼容 AOT，也不增加 CUDA、DirectML、TensorRT 或其它 GPU support。最终同机报告 `artifacts/yolo-benchmark/onnxruntime-v1.json`（SHA-256 `41FC378B60C777E6B9BA81F9AB05F3C96D1858FBDB1E6889D44C07D2AC00F95D`）使用 4 ORT intra-op threads / 1 inter-op thread、sequential、all optimization 和 `CPUExecutionProvider`；该设置不包含 process affinity 或 OS 级 4-core cap。bus/zidane raw ORT mean 约 `22.81` / `22.80 ms`，Detect mean 约 `25.05` / `24.78 ms`，serial 约 `39.88` / `40.55 ops/s`，2 workers 约 `55.44` / `57.47 ops/s`。两图均为 98 次，并逐次对照冻结 manifest SHA-256 `76c66686792c8cb1de1cf1ba82b2c90882fb33fe49b0eb6414b9b6b8f4ca9ed9`。取消只在同步 native `Run` 的前后边界观察。PyTorch/Ultralytics “real-time” 数据通常含优化 GPU/TorchScript/TensorRT、不同输入、batching 或硬件；本机 PyTorch 为 `2.6.0+cpu`，RTX 4060 Ti 未使用，因此 ORT 结果只是 CPU baseline，不是 CPU/GPU 等价。YOLO11n 训练质量、该可选 ORT backend 的 Linux qualification、FP16、INT8、动态 shape、YOLOv10 end-to-end、segmentation、pose、OBB 与 classification 未声明支持；这不改变 core/video 在 `linux-x64` 的独立验证。

2026-12-17 新增 [Indra OCR](../../src/Maomi.LLM.Runtime.Ocr.Indra/README.md)。固定 v1.2.0 的检测、文字分类、基础识别和中日韩识别图，支持单行和正向整页图片。已用真实权重验证 Windows x64 JIT、Native AOT 和 Web 三个 OCR 接口。

2026-12-17 新增 [QingYi-MT 140M](../../src/Maomi.LLM.Runtime.Translation.QingYi/README.md) 固定版本 INT8 中英互译。专用 C# 加载器支持原始四文件目录，Windows x64 JIT 和 AVX2 Native AOT 均已用真实权重验证。

2026-12-15 新增 JevEmbed KaLM Mini、JevEmbed Qwen3、Hy-MT3、IndexTranslate、PLaMo、SMALL-100 的[原始 Safetensors 直接加载](safetensors.md)。

2026-12-09 新增：BGE-small-en-v1.5、BGE-small-zh-v1.5、E5-small-v2、GTE-small（本地资料），对应独立 BGE/E5/GTE 包，通过 Core 生产会话/任务执行原生 safetensors F32/F16；Windows x64 JIT Scalar/AVX2 与 AVX2 AOT、独立参考、检索排序和任务/资源生命周期均实测。此项不扩展为任意 BERT、其它架构或未知量化类型的承诺，统一 CLI 默认注册范围亦未随之自动扩大。以下早期矩阵继续保留其当时范围。

2026-12-08 补充：Core 已支持单文件 safetensors 解析，MiniLM 模块已支持原始 F32 safetensors 推理；见 [范围与 SDK 示例](safetensors.md)、新验收记录（本地资料）。以下表格保留早期 GGUF/JEV 阶段的验收范围和计数。

本表只声明 2026-12-08 在 Microsoft Windows 11 Pro x64 10.0.26300、Intel i5-13600KF 的实测。构建 SDK 10.0.400，NativeAOT ILCompiler 10.0.11；不是通用 GGUF 推理声明。

| 范围 | 容器/存储 | 架构/计算 | 实测 |
| --- | --- | --- | --- |
| GGUF v3、小端、单文件 | 有界 metadata/directory；F32/F16/Q8_0/Q4_0/I8/I32 已登记 layout | layout 可读不等于可执行 | 审查修复后Runtime JIT/AOT 全量94/94，CLI各54/54（含字符设备NUL） |
| `maomijev / jev.int8-recurrent.v1` schema1 | 固定 I8 embedding/W1/W2、I32 bias/LUT | 纯 C# 标量，固定参考协议 | win-x64 JIT 与 NativeAOT；原500单步逐项 parity；原零根50链/250步；rawbin oracle重新基线100零根链/500步 |
| F32/F16/Q8/Q4 模型 | 仅上述 layout 检查 | 当前不提供这些类型的模型计算/量化兼容性 | 不能据 layout Supported 推导 Compute Supported |
| 未知 architecture/profile/tensor/quantization version | 能识别的部分保留，未知项给具体 issue | Unsupported 或 NotEvaluated，不能执行 | CLI退出3；若同有损坏则按退出优先级 |
| 旧版本、大端、split GGUF | 明确拒绝 | 不执行 | CLI退出3 |
| Linux/macOS/其他RID、其他模型、SIMD | 未验收 | 不作支持承诺 | 未测 |

当时的 JIT DLL 使用 .NET 10，当前默认构建使用 .NET 11；win-x64 NativeAOT EXE 无需单独安装 .NET，依赖 Windows 的 KERNEL32/ADVAPI32/bcrypt/ole32/UCRT 基础组件。本机运行成功不构成所有 Windows版本或最小OS镜像的支持证明；完整OS镜像容量、RSS/并发容量与Linux未验证。

模型输入要求实际句柄可读且可seek；Windows字符设备NUL不符合，Inspect/Load均以IoError拒绝而不访问Length，不创建mapping并归还预算。此要求只针对模型；events输入仍支持不可seek的只读流，JIT/AOT命名管道实际取消测试均通过。

核心/默认发布目录没有 ONNX、GGML 原生推理库、CUDA、Python、PyTorch 或训练依赖。显式选择可选 `Maomi.LLM.Runtime.Vision.Yolo.OnnxRuntime` 时才引入 CPU ONNX Runtime native dependency；DirectML、CUDA、TensorRT 仍未提供。开发 exporter/signal helper 使用 Python，不随 CLI发布。完整目录包含符号计量、ZIP与依赖列表见 Task 9证据（本地资料）。


## 社区决策集中整合更新

| 固定 profile | 可用容器 | 输入能力 | 资格说明 |
|---|---|---|---|
| JevOS v4/v5 | 各自官方 Q8_0 GGUF | 原二元/Choose/Score，512 prompt IDs | 必须分别显式注册 llama adapter |
| Verdict Small revision 085a41e | 原始 F32 safetensors + 固定 companion；原 F32 GGUF | 32 KiB state、JSON 展开、504/453 chunk；option 编码512 | 无跨请求 cache/KV |
| Watt Flash revision d49a3a8 | 原始 BF16/F32 safetensors + 固定 companion；原 F32 GGUF | 总请求8192，独立题 segment/reset position，global/local | 长输入需显式提高 Core workspace 限额 |

实际独立参考、JIT/AOT/包消费者结果与完整性边界见集中报告（本地资料）。不代表任意同架构 checkpoint 或完整图执行。
