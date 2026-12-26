# Maomi.LLM.Models

按模型 ID 下载固定版本的权重和配套文件。下载器独立于推理包，支持 HTTP 和 SOCKS5 代理。

`indra-ocr` 包含文字行检测、文字分类、基础和中日韩识别图及配套词表。把 `model.EntryPath` 交给 `Maomi.LLM.Runtime.Ocr.Indra` 的 `IndraRuntime.Load`，离线使用时保留同目录五个文件。请先核对[权重许可](https://huggingface.co/datalab-to/indra-ocr/blob/a04fa100e778192aa54d040a983983c6d3ee4ce5/LICENSE)。

`pleias-ocr` 和 `pleias-ocr-extended` 固定 PleIAs 的 MIT FP32 ONNX 模型。前者下载 114.43 MiB，后者下载 218.32 MiB；扩展版额外包含 CJK、RTL、World 手写和古文字模块。把 `EntryPath` 交给 `Maomi.LLM.Runtime.Ocr.Pleias` 的 `PleiasRuntime.Load`。默认清单不下载约 1.5 GiB 的可选 EnGram 字典，官方运行时会回退到纯贪心手写解码。运行前需安装官方 `pleias-ocr` Python 包和 ONNX Runtime CPU；容器镜像已经内置。

从 `0.1.0` 起，中英互译可下载 `qingyi-mt-140m`（143.85 MB）；当前稳定版为 `0.1.6`。将 `model.EntryPath` 交给 `Maomi.LLM.Runtime.Translation.QingYi` 的 `QingYiTranslationRuntime.Load`。离线部署时保留下载目录中的全部四个文件。

```csharp
using Maomi.LLM.Models;

using var downloader = new ModelDownloader();
var model = await downloader.DownloadAsync("bge-small-zh-v1.5", "models");
Console.WriteLine(model.EntryPath);
```

使用本地代理时改用 `new ModelDownloader(proxy: "http://127.0.0.1:7890")`，端口以本机配置为准。
使用国内 ModelScope 镜像时改用 `new ModelDownloader(ModelDownloadSource.ModelScope)`；需要先尝试 Hugging Face、失败后回退时使用 `ModelDownloadSource.Auto`。只有目录中记录并确认可用的 ModelScope 仓库才会用于下载；GitHub 仓库、社区转换仓库和没有映射的标签不会假设存在同名镜像。权重、配置和词表仍按 SHA-256 校验。
通过 `ModelCatalog.All` 和 `ModelCatalog.Get(id).Files` 查询仓库、版本、文件地址和大小。
`ModelKind.Ready` 可直接交给对应模型包，`Source` 需要转换，`Reference` 仅供对照。
PP-OCR 的 ONNX 识别模型使用 `Maomi.LLM.Runtime.Onnx` 的 `loader.LoadOnnx(model.EntryPath, [1, 3, 48, 320])` 加载。识别文字还需要与模型匹配的字典和 CTC 解码。
重复执行会校验已有文件并续传未完成的下载。已存在但校验失败的正式文件会保留，请另选目录或移走冲突文件。

PP-OCRv5 Mobile 可选 `pp-ocrv5-mobile-rec-safetensors`。PP-OCRv6 Tiny 可选 `pp-ocrv6-tiny-rec-safetensors`、`pp-ocrv6-tiny-rec-gguf-f16` 或 `pp-ocrv6-tiny-rec-gguf-f32`。下载后将 `model.EntryPath` 交给对应的 `PpOcrV5Runtime.Load` 或 `PpOcrV6Runtime.Load`。下载器会为 Safetensors 同时获取 `config.json`。

PP-OCRv6 Small 和 Medium 的识别 ID 分别以 `pp-ocrv6-small-rec-` 和 `pp-ocrv6-medium-rec-` 开头，可选 `onnx`、`safetensors`、`gguf-f16` 或 `gguf-f32`。使用 `PpOcrV6Runtime.Load` 加载。检测模型 `pp-ocrv6-tiny-det-onnx` 和 `pp-ocrv6-small-det-onnx` 使用 `PpOcrV6Runtime.LoadDetector` 加载。
