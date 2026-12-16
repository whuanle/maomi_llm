# PP-OCRv6 文字检测 CPU 对照

2026-12-15 在 Windows 11 x64、Core i5-13600KF、.NET 10.0.11 Release 上测量。进程固定在逻辑处理器 0、2、4、6。两边读取同一份 Tiny 和 Small ONNX 权重，均使用 CPU。下表单位为毫秒，取三轮 P50 的中位数。每轮启动独立进程，每项预热 8 次、计时 21 次。[原始计时及模型哈希](measurements.json)

| 模型 | 测量范围 | 线程上限 | SimdPaddleOCR | Maomi 优化前 | Maomi 优化后 | 耗时下降 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Tiny | ONNX 推理 | 1 | 32.35 | 44.49 | 38.97 | 12.4% |
| Tiny | ONNX 推理 | 4 | 10.18 | 15.02 | 12.62 | 16.0% |
| Tiny | 整页检测 | 4 | 11.38 | 17.59 | 15.35 | 12.7% |
| Small | ONNX 推理 | 1 | 88.59 | 108.71 | 98.76 | 9.2% |
| Small | ONNX 推理 | 4 | 25.45 | 32.77 | 27.62 | 15.7% |
| Small | 整页检测 | 4 | 27.32 | 35.46 | 30.56 | 13.8% |

## 输入与计时

将日程表截图在右侧或下方补白为正方形，使两边都处理 640 × 640 像素。ONNX 推理共用同一份归一化 FP32 输入，提前按各引擎要求排成 NCHW 或 NHWC。计时包含输入复制、执行和复制完整概率图。整页检测从 RGB24 像素开始，各自执行预处理、推理和提框，不计文件解码、模型加载和逐框识别。

两边的两个模型都检出 15 个区域。Maomi 本轮优化前后及单线程和四线程的概率图逐位相同。四线程推理期间，按进程 CPU 时间除以墙钟时间估算占用的逻辑处理器数，Tiny 从 3.24 到 3.57，Small 从 3.60 到 3.68。测试只覆盖这张图的延迟，无法据此判断其他页面的精度或并发吞吐量。

## 输出一致性

另用原始日程表和订单截图核对 Maomi 优化前后的结果。Tiny 和 Small 在单线程、四线程下的检测概率图均逐位一致，文字框坐标和分数相同。再用边长 128 至 640、步长 32 的正方形随机输入逐一检查，两个模型共 34 组概率图的 SHA-256 均与优化前相同。

共享卷积实现的 Small 和 Medium ONNX 识别模型各复测了 176 行文字和 13 个字段，识别文本均与优化前相同。

## 复测

本项目独立引用 [SimdPaddleOCR 源码](https://github.com/sdcb/SimdPaddleOCR/tree/6c879aad45de8fcf870a65c9531d3bc7da72fb77) 及其 [SimdOnnx 子模块](https://github.com/sdcb/SimdOnnx/tree/9eb6fca69741bbba26581ed921b8d827bde8a65f)。通过对照项目的测试程序集访问权限调用检测器使用的 CPU 会话。生产包不依赖这两个项目。

构建时将 MSBuild 属性 `SimdRoot` 设为带子模块的源码根目录。`OCR_MODELS` 指向模型缓存，其中包含 `images/agenda.png`、`pp-ocrv6-tiny-det-onnx/inference.onnx` 和 `pp-ocrv6-small-det-onnx/inference.onnx`。将 `OCR_ENGINE` 分别设为 `simd` 和 `maomi`，从不同的工作目录启动 Release 程序。使用相同的 CPU 亲和性，按记录的次序交替运行。程序将各次计时输出到标准输出，并将概率图写入当前目录。原始数据保留了上次测试的 `previousRuns`。本次三轮计时记录在 `runs` 中，`before` 为本轮优化前保留的构建，`optimized` 为本轮优化后的构建。
