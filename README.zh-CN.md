# Maomi.LLM

[English](README.md) · 简体中文

**Maomi.LLM 是用 C# 编写的本地 AI 推理框架，让 .NET 应用直接用 CPU 运行模型。** 你可以用它识别扫描件中的发票信息、按语义检索文档、翻译文本、给工单分类，或检测视频中的目标。BGE、PP-OCR、QingYi 和 YOLO 都有内置的 C# 实现，无需 GPU、Python 或独立的推理服务。

按任务选择 NuGet 包，从 Hugging Face 或 ModelScope 下载一次模型权重，之后就能离线运行。桌面应用可以直接加载模型。ASP.NET Core 服务可以让多个并发会话共用一份权重，并限制推理占用的 CPU 核心数。部分模型包还支持 NativeAOT 发布。

**[中文文档](https://docs.whuanle.cn/zh/maomi_runtime) · [快速入门](https://docs.whuanle.cn/zh/maomi_runtime/01-start) · [NuGet 包](https://www.nuget.org/packages?q=Maomi.LLM.Runtime)**

## 支持的模型

| 任务 | 模型 | 应用场景 |
| --- | --- | --- |
| 文本向量 | BGE Small v1.5（中、英文）、MiniLM L6 v2、多语言 MiniLM、E5 Small v2、多语言 E5、GTE Small、MPNet、Granite、Nomic、JevEmbed（KaLM Mini 和 Qwen3） | 按语义检索文档段落，结合 BM25 精确匹配商品编号和错误码。 |
| 文字识别 | PP-OCR v3、v4、v5 Mobile、v6（Tiny、Small、Medium）、Indra、Pleias、Pleias Extended | 识别单行文字、定位整页文字，或将表格提取为 Markdown。 |
| 目标检测 | YOLOv8n，静态 640 × 640 FP32 ONNX 导出模型 | 从图片、视频文件和 RTSP 摄像头画面中检测目标，返回类别、置信度和坐标。 |
| 翻译 | QingYi-MT 140M、Marian OPUS、SMALL-100、M2M100-418M、Hy-MT3 1.8B、IndexTranslate 2B、PLaMo 3 Translate 0.8B | 用同一份 QingYi INT8 权重完成中英互译，或用 SMALL-100 处理多语言文本。 |
| 决策与分类 | JevOS v4 和 v5、Verdict Small、Watt Flash | 判断给定材料是否支持某个结论，或为工单选择最合适的分类。 |

[模型清单](https://docs.whuanle.cn/zh/maomi_runtime/01-download)列出了具体版本、文件大小和加载方式。Marian 和 M2M100-418M 需要转换权重，YOLO 使用本地导出的模型。Pleias 依赖 Python 和 ONNX Runtime，视频解码使用 FFmpeg。

## CPU 性能对比

### 四核本地推理

在 Ubuntu 上，从 JPEG 解码到输出检测框，**YOLOv8n 每秒处理 59.24 张图片**，ONNX Runtime 为 29.90 张。8 个客户端并发英译中时，**SMALL-100 每秒翻译 11.25 句**，CTranslate2 为 5.17 句。

图中每个数值都是 Maomi.LLM 吞吐量除以同一台机器上对照引擎的吞吐量。虚线代表 **1 倍**，数值越高越好。

![Windows 和 Ubuntu 上的吞吐量倍数。MiniLM 为 1.23 和 1.25，OCR 检测为 1.38 和 1.66，YOLOv8n 为 1.67 和 1.98，Marian 为 1.39 和 1.95，SMALL-100 为 1.66 和 2.17，M2M100 为 1.52 和 1.79。](assets/readme/cpu-throughput.svg)

每格依次为 **Maomi.LLM / 对照引擎** 的实测吞吐量。点击模型名可查看原始 CSV。

| 测试任务 | 对照引擎 | Windows 11 | Ubuntu |
| --- | --- | ---: | ---: |
| [MiniLM L6 v2](https://docs.whuanle.cn/api/docs/zh/maomi_runtime/data/embedding-1227-cpu.csv) · 次/秒 | ONNX Runtime | **1,261.97**&nbsp;/&nbsp;1,024.22 | **1,425.87**&nbsp;/&nbsp;1,136.26 |
| [PP-OCR v6 Tiny 检测](https://docs.whuanle.cn/api/docs/zh/maomi_runtime/data/ocr-1227-tiny.csv) · 页/秒 | OpenVINO / ONNX Runtime¹ | **163.94** / 119.22 | **119.34** / 71.87 |
| [YOLOv8n](https://docs.whuanle.cn/api/docs/zh/maomi_runtime/data/vision-1228-yolo.csv) · 张/秒 | ONNX Runtime | **61.15** / 36.67 | **59.24** / 29.90 |
| [Marian](https://docs.whuanle.cn/api/docs/zh/maomi_runtime/data/translation-cpu-pool.csv) · 句/秒 | CTranslate2 | **40.44** / 29.02 | **44.12** / 22.67 |
| [SMALL-100](https://docs.whuanle.cn/api/docs/zh/maomi_runtime/data/translation-cpu-pool.csv) · 句/秒 | CTranslate2 | **14.09** / 8.50 | **11.25** / 5.17 |
| [M2M100-418M](https://docs.whuanle.cn/api/docs/zh/maomi_runtime/data/translation-cpu-pool.csv) · 句/秒 | CTranslate2 | **6.83** / 4.51 | **6.09** / 3.41 |

¹ OCR 在 Windows 上对比 OpenVINO 2026.5.1，在 Ubuntu 上对比 ONNX Runtime 1.32.0。两台主机上的 MiniLM 均对比 ONNX Runtime 1.32.0，YOLO 对比 ONNX Runtime .NET 1.23.2，翻译对比 CTranslate2 4.9.3。

测试使用 2026 年 12 月 27–28 日的 .NET 11 Release 源码构建，取预热后多轮测试的中位数。Windows 主机使用 Core i5-13600KF，Ubuntu 主机使用 Ryzen 7 8745H。每组对比在同一台主机上使用相同输入，固定在相同的 4 个逻辑处理器上运行。

- **文本向量**测试使用 MiniLM 的 NativeAOT 构建，4 个请求并发，计时包含分词、编码和向量输出。6 个模型、2 台主机、2 种并发量共 24 组配置，每组都与该项最快的对照引擎比较。吞吐量增幅的中位数为 **30.9%**，P95 延迟降幅的中位数为 **21.15%**。
- **OCR** 使用 4 个会话，每轮处理 100 页，只计从 640 × 640 输入张量到输出文字检测概率图的时间。图片解码、提取文本框和文字识别需要另计。
- **YOLO** 在单个会话中使用 4 个线程，每轮处理内存中的 1,000 张 COCO JPEG 图片。Ubuntu 上 P95 为 **18.67 毫秒**，ONNX Runtime 为 **35.19 毫秒**。摄像头采集和视频解码耗时另计。
- **翻译**测试中，8 个客户端每轮翻译 FLORES-200 的 100 个句子，均使用 FP32 权重和贪心解码。Maomi 逐句返回，CTranslate2 每批最多返回 8 句。Ubuntu 上 SMALL-100 的峰值内存比 CTranslate2 **高 29 MiB**，Windows 上 M2M100 的 P99 延迟**高 129 毫秒**。

### 8 个客户端并发调用 HTTP 决策服务

JevOS v5 在 Maomi.LLM 上的 P95 延迟为 **1.88 秒**，在 llama.cpp 上为 **4.66 秒**。下图的计时包含 HTTP 往返、排队、分词和推理，数值越低越好。

![端到端 P95 延迟，单位为毫秒，依次为 Maomi.LLM 和对照引擎。JevOS v4 Q8 为 1924 和 4039，v5 Q8 为 1881 和 4658，v4 Q4 为 2261 和 3730，Verdict Small 为 262 和 318，Watt Flash 为 456 和 550。](assets/readme/http-p95.svg)

| 模型 | 对照引擎 | Maomi.LLM 请求/秒 | 对照请求/秒 | 双方答对题数 |
| --- | --- | ---: | ---: | ---: |
| JevOS v4 Q8_0 | llama.cpp | **6.72** | 2.22 | 89/100 |
| JevOS v5 Q8_0 | llama.cpp | **6.54** | 2.21 | 88/100 |
| JevOS v4 Q4_K_M | llama.cpp | **5.59** | 3.28 | 88/100 |
| Verdict Small | PyTorch | **47.04** | 37.36 | 53/100 |
| Watt Flash | PyTorch | **26.65** | 21.65 | 64/100 |

题集包含 50 道 JevBench 和 50 道 BoolQ。每组对照的 100 个判定结果全部一致，输出概率存在差异。运行 JevOS 时，Maomi 使用 INT8 激活并直接返回二元判定，llama.cpp 通过约束生成一个词元作答。Verdict Small 和 Watt Flash 使用 FP32。

测试于 2026 年 12 月 22 日在 Windows 上进行，使用 i5-13600KF 的 4 个性能核。JevOS 各配置取一次选定的运行结果，两个分类模型取三轮中位数。[HTTP 原始数据](https://docs.whuanle.cn/api/docs/zh/maomi_runtime/data/decision-http.csv) · [测试配置](https://docs.whuanle.cn/zh/maomi_runtime/07-decision) · [完整 CPU 性能报告](https://docs.whuanle.cn/zh/maomi_runtime/appendix/01-model-performance)

多个应用需要共用模型时，可以部署 [Maomi LLM Web](src/Maomi.LLM.Web/README.md)。源码构建和运行时设计见[开发文档](docs/README.md)。
