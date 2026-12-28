# Maomi.LLM

English · [简体中文](README.zh-CN.md)

**Maomi.LLM is a C# inference framework for running AI models on the CPU in .NET applications.** You can read scanned invoices, search documents by meaning, translate text, route support tickets and detect objects in video. The built-in C# implementations of BGE, PP-OCR, QingYi and YOLO run without a GPU, Python or a separate inference server.

Install the NuGet packages for the tasks you need. Download the weights once from Hugging Face or ModelScope, then run offline. A desktop app can load a model directly. An ASP.NET Core service can share one copy of the weights across concurrent sessions and limit how many CPU cores they use. Selected packages also support NativeAOT.

**[Documentation](https://docs.whuanle.cn/en/maomi_runtime) · [Quick start](https://docs.whuanle.cn/en/maomi_runtime/01-start) · [NuGet packages](https://www.nuget.org/packages?q=Maomi.LLM.Runtime)**

## Supported models

| Task | Models | What you can do |
| --- | --- | --- |
| Text embeddings | BGE Small v1.5 (Chinese and English), MiniLM L6 v2, multilingual MiniLM, E5 Small v2, multilingual E5, GTE Small, MPNet, Granite, Nomic, JevEmbed (KaLM Mini and Qwen3) | Rank passages by meaning. Combine vectors with BM25 to match product IDs and error codes. |
| OCR | PP-OCR v3, v4, v5 Mobile and v6 (Tiny, Small, Medium), Indra, Pleias and Pleias Extended | Recognize individual lines, locate text on a page or extract tables as Markdown. |
| Object detection | YOLOv8n, static 640 × 640 FP32 ONNX export | Return labels, confidence scores and bounding boxes for images, video files and RTSP streams. |
| Translation | QingYi-MT 140M, Marian OPUS, SMALL-100, M2M100-418M, Hy-MT3 1.8B, IndexTranslate 2B, PLaMo 3 Translate 0.8B | Translate between Chinese and English with one QingYi INT8 model, or use SMALL-100 for multilingual text. |
| Decisions and classification | JevOS v4 and v5, Verdict Small, Watt Flash | Check whether evidence supports a claim or choose the best label for a ticket. |

The [model catalog](https://docs.whuanle.cn/en/maomi_runtime/01-download) lists specific checkpoints, file sizes and loaders. Marian and M2M100-418M need converted weights. YOLO uses a local export. Pleias needs Python and ONNX Runtime, and video decoding uses FFmpeg.

## CPU benchmarks

### Local inference on four cores

On Ubuntu, **YOLOv8n processed 59.24 images/s** from JPEG to final boxes, compared with **29.90** for ONNX Runtime. With eight clients translating English to Chinese, **SMALL-100 processed 11.25 sentences/s** versus **5.17** for CTranslate2.

Each bar shows Maomi.LLM throughput divided by the reference engine’s throughput on the same machine. The dashed line marks **1×**. Higher is better.

![Throughput ratios on Windows and Ubuntu. MiniLM 1.23× and 1.25×, OCR detection 1.38× and 1.66×, YOLOv8n 1.67× and 1.98×, Marian 1.39× and 1.95×, SMALL-100 1.66× and 2.17×, M2M100 1.52× and 1.79×.](assets/readme/cpu-throughput.svg)

Each cell shows **Maomi.LLM / reference** in units per second. The model links open the underlying CSV files.

| Workload | Reference engine | Windows 11 | Ubuntu |
| --- | --- | ---: | ---: |
| [MiniLM L6 v2](https://docs.whuanle.cn/api/docs/en/maomi_runtime/data/embedding-1227-cpu.csv) · queries/s | ONNX Runtime | **1,261.97**&nbsp;/&nbsp;1,024.22 | **1,425.87**&nbsp;/&nbsp;1,136.26 |
| [PP-OCR v6 Tiny detector](https://docs.whuanle.cn/api/docs/en/maomi_runtime/data/ocr-1227-tiny.csv) · pages/s | OpenVINO / ONNX Runtime¹ | **163.94** / 119.22 | **119.34** / 71.87 |
| [YOLOv8n](https://docs.whuanle.cn/api/docs/en/maomi_runtime/data/vision-1228-yolo.csv) · images/s | ONNX Runtime | **61.15** / 36.67 | **59.24** / 29.90 |
| [Marian](https://docs.whuanle.cn/api/docs/en/maomi_runtime/data/translation-cpu-pool.csv) · sentences/s | CTranslate2 | **40.44** / 29.02 | **44.12** / 22.67 |
| [SMALL-100](https://docs.whuanle.cn/api/docs/en/maomi_runtime/data/translation-cpu-pool.csv) · sentences/s | CTranslate2 | **14.09** / 8.50 | **11.25** / 5.17 |
| [M2M100-418M](https://docs.whuanle.cn/api/docs/en/maomi_runtime/data/translation-cpu-pool.csv) · sentences/s | CTranslate2 | **6.83** / 4.51 | **6.09** / 3.41 |

¹ The OCR detector ran against OpenVINO 2026.5.1 on Windows and ONNX Runtime 1.32.0 on Ubuntu. MiniLM used ONNX Runtime 1.32.0 on both hosts, YOLO used ONNX Runtime .NET 1.23.2 and translation used CTranslate2 4.9.3.

These are medians from warmed-up .NET 11 Release source builds tested on December 27–28, 2026. Each pair used the same inputs and four pinned logical processors on a Core i5-13600KF (Windows) or Ryzen 7 8745H (Ubuntu).

- **Embeddings.** MiniLM ran under NativeAOT with four concurrent requests, including tokenization and vector output. Across six models, two hosts and two concurrency levels, the median throughput gain over the fastest reference in each of the 24 configurations was **30.9%**. Median P95 latency fell **21.15%**.
- **OCR.** Four sessions processed 100 pages per run. The timer covered the 640 × 640 input tensor through the detection probability map. Image decoding, box extraction and text recognition take additional time.
- **YOLO.** One session with four threads processed 1,000 in-memory COCO JPEGs per run. Ubuntu P95 was **18.67 ms** versus **35.19 ms**. Camera capture and video decoding are separate costs.
- **Translation.** Eight clients translated 100 FLORES-200 sentences per run with FP32 weights and greedy decoding. Maomi returned each sentence as it finished. CTranslate2 returned batches of up to eight. On Ubuntu, SMALL-100 used **29 MiB more** peak memory. On Windows, M2M100 P99 was **129 ms higher**.

### HTTP decisions with eight clients

For JevOS v5, P95 latency was **1.88 seconds** on Maomi.LLM and **4.66 seconds** on llama.cpp. The chart includes HTTP, queueing, tokenization and inference. Lower is better.

![End-to-end P95 in milliseconds, Maomi.LLM versus the reference. JevOS v4 Q8 1,924 vs 4,039, v5 Q8 1,881 vs 4,658, v4 Q4 2,261 vs 3,730, Verdict Small 262 vs 318, Watt Flash 456 vs 550.](assets/readme/http-p95.svg)

| Model | Reference | Maomi.LLM req/s | Reference req/s | Correct on both |
| --- | --- | ---: | ---: | ---: |
| JevOS v4 Q8_0 | llama.cpp | **6.72** | 2.22 | 89/100 |
| JevOS v5 Q8_0 | llama.cpp | **6.54** | 2.21 | 88/100 |
| JevOS v4 Q4_K_M | llama.cpp | **5.59** | 3.28 | 88/100 |
| Verdict Small | PyTorch | **47.04** | 37.36 | 53/100 |
| Watt Flash | PyTorch | **26.65** | 21.65 | 64/100 |

Each pair returned the same labels on all 50 JevBench and 50 BoolQ questions. Probabilities differed. Maomi used INT8 activations for JevOS and returned a binary decision directly. llama.cpp generated one constrained token. Verdict Small and Watt Flash used FP32.

The December 22, 2026 tests ran on four performance cores of the i5-13600KF under Windows. Each JevOS result is one selected run. The two classifiers use medians of three runs. [HTTP measurements](https://docs.whuanle.cn/api/docs/en/maomi_runtime/data/decision-http.csv) · [Test settings](https://docs.whuanle.cn/en/maomi_runtime/07-decision) · [Full CPU report](https://docs.whuanle.cn/en/maomi_runtime/appendix/01-model-performance)

To share models across applications, deploy [Maomi LLM Web](src/Maomi.LLM.Web/README.md). For source builds and runtime internals, see the [developer guides](docs/README.md) in Chinese.
