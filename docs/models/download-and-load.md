# 模型下载、文件选择与 Maomi LLM 加载指南

2026-12-17 更新。轻量中英互译见 [QingYi-MT 140M 下载和加载](../../src/Maomi.LLM.Runtime.Translation.QingYi/README.md)。请使用专用加载器读取固定版本的 `model.bin`。

核对日期：2026-12-08。本文覆盖本轮选定的 **4 套 OCR、3 个翻译、3 个文本决策模型**。模型从上游下载到用户自己的模型目录；本指南不通过 NuGet 或 GitHub 附件分发权重。

## 1. 先确认“下载了什么”和“能不能运行”

Maomi 的 `ModelLoader.Load(...)` 接收已实现模型 profile 的 GGUF，也已支持单文件 **safetensors 原生加载**；首个可执行原生模型是 MiniLM-L6-v2 F32，需要同目录配置、分词器和词表，见 [完整示例与范围](safetensors.md)。其他 safetensors 架构可解析目录，但仍需对应模型适配器。PyTorch `.bin`、Paddle `.pdiparams`、OpenVINO `.xml/.bin` 不能直接传给它；改文件后缀不会完成转换。

即使下载的是 GGUF，也必须同时匹配架构、量化、tokenizer、前后处理和模型专用 profile。**能够读取 GGUF 目录，不等于能够加载并推理。**

本轮十个候选系统目前没有已验收的完整 Maomi 原生执行路径。CPU runtime 正在并行开发；下面逐模型给出实际文件和当前缺口，统一加载示例使用仓库内已验证的 JEV 事件参考模型。热门文本决策 JEV/JevOS 与这个事件参考模型不是同一种协议。

核对接口以 [ModelLoader.cs](../../src/Maomi.LLM.Runtime/ModelLoader.cs)、[LoadedModel.cs](../../src/Maomi.LLM.Runtime/LoadedModel.cs)、[显式适配协议](../../src/Maomi.LLM.Runtime/Extensibility/ModelAdapter.cs)和 [CLI 入口](../../src/Maomi.LLM.Cli/Program.cs)为依据。使用其他版本时，先执行该版本的 `inspect`，再按该版本已验收的模型文档选择会话 API。

| 模型系统 | 上游主要格式 | 本机准备的 Maomi/GGUF 文件 | 当前加载状态 |
|---|---|---|---|
| Granite Docling v2 500M | safetensors | 尚无该模型的 Maomi 导出 | 待视觉、文档解码和架构适配 |
| GLM-OCR | safetensors | 尚无该模型的 Maomi 导出 | 待视觉、tokenizer 和架构适配 |
| LightOnOCR-3 0.8B | safetensors | 尚无该模型的 Maomi 导出 | 待 Qwen3.5 视觉/混合注意力适配 |
| PP-OCRv6 | Tiny / Small 检测，Small / Medium 识别 | ONNX 检测及识别，Safetensors 和 GGUF 识别 | PpOcrV6Runtime.LoadDetector 和 Load |
| Indra OCR | ONNX 和 meta.json | `indra-ocr`，16.01 MB | [IndraRuntime.Load](../../src/Maomi.LLM.Runtime.Ocr.Indra/README.md)，单行、检测和正向整页 |
| HY-MT2 1.8B | safetensors；官方另有 GGUF | 官方 `Hy-MT2-1.8B-Q8_0.gguf` 可单独取得 | 官方 GGUF 尚不等于 Maomi 已支持 |
| NLLB-200 distilled 600M | PyTorch | 尚无该模型的 Maomi 导出 | 待 encoder-decoder 和 tokenizer 适配 |
| Marian OPUS 英中 | PyTorch | 已有本地研究用 F16/Q8_0 自定义 GGUF | 对应可执行 profile 尚未完成 |
| JevEmbed Qwen3 0.6B | F32 Safetensors | 原始权重、config.json、tokenizer.json | [直接加载并生成向量](safetensors.md) |
| JevEmbed KaLM Mini | F32 Safetensors | 原始权重、config.json、tokenizer.json | [直接加载并生成向量](safetensors.md) |
| JevOS v4 | 官方 Q8 GGUF；另有 OpenVINO | `jevos-v4-q8_0.gguf` | 本轮默认元数据额度先拒绝解析，尚未进入架构/计算验证 |

## 2. 下载方法与目录

以下命令从项目根目录执行，使用 Python 3.12 的标准库下载工具，不需要安装 PyTorch、Paddle 或 Transformers。

```powershell
# 下载并校验全部十个系统；约 18.51 GB，飞桨两个组件分目录保存
python tools/model-bench/download.py --root G:/models/maomi-bench

# 也可以只下载一个或多个模型；各节给出准确的 --only 参数
python tools/model-bench/download.py --root G:/models/maomi-bench --only glm-ocr
```

目录可以改成其他可读路径，后续代码使用相同路径即可。模型 ID、上游仓库和固定 revision 在 [catalog.json](../../tools/model-bench/catalog.json) 中。下载工具根据固定 revision 获取精确文件清单，校验字节数以及上游 LFS SHA-256 或 Git blob SHA-1，然后才把临时文件发布为最终文件；中断后重新运行同一命令即可续传。

`--only` 限制下载文件范围，但工具仍会读取整份 catalog 的小型版本元数据。它生成：

- `G:/models/maomi-bench/catalog.lock.json`：固定来源、每个文件的完整下载 URL、字节数和校验值。
- `G:/models/maomi-bench/download-status.json`：本次请求范围内的成功文件与错误；`--only` 的成功不代表其他未选择模型已经下载。

也可以打开各节的**固定版本文件列表**手动下载。不要混用不同 revision 的权重、配置或 tokenizer。保留模型卡、许可证及本地来源记录。下文“所需文件”列的是当前源模型/参考实现需要保留的资产；它不是尚未实现的 Maomi profile 的部署文件承诺。

## 3. OCR 模型

### 3.1 Granite Docling v2 500M

来源：[模型卡](https://huggingface.co/ibm-granite/granite-docling-v2-500m) · [固定版本文件列表](https://huggingface.co/ibm-granite/granite-docling-v2-500m/tree/5c755096c2bda47ca448794fb842f758dd959a58)。

```powershell
python tools/model-bench/download.py --root G:/models/maomi-bench --only granite-docling-v2-500m
```

保存目录：`G:/models/maomi-bench/granite-docling-v2-500m/`。

| 用途 | 文件 |
|---|---|
| 权重，1,153,217,716 B | `model.safetensors` |
| 网络与生成配置 | `config.json`、`generation_config.json` |
| 图像/文档处理配置 | `processor_config.json` |
| tokenizer 与模板 | `tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja` |
| 来源说明 | `README.md` |

Maomi 加载文件：**目前没有已发布或已验收的对应 Maomi GGUF**。需要完成视觉 encoder、密度路由、文档任务/解码及对应导出；不能直接加载 `model.safetensors`。上游的纯文字 OCR 任务提示为 `<doclang> [<ocr>]`，这属于未来前后处理契约的一部分。

### 3.2 GLM-OCR

来源：[模型卡](https://huggingface.co/zai-org/GLM-OCR) · [固定版本文件列表](https://huggingface.co/zai-org/GLM-OCR/tree/2e85a62840ccac27daa451df36c736c4636b8628)。

```powershell
python tools/model-bench/download.py --root G:/models/maomi-bench --only glm-ocr
```

保存目录：`G:/models/maomi-bench/glm-ocr/`。

| 用途 | 文件 |
|---|---|
| 权重，2,650,579,464 B | `model.safetensors` |
| 网络与生成配置 | `config.json`、`generation_config.json` |
| 图像处理配置 | `preprocessor_config.json`、`processor_config.json` |
| tokenizer 与模板 | `tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja` |
| 来源说明 | `README.md` |

Maomi 加载文件：**待对应架构和 GGUF profile 完成后确定**。当前源权重用于离线研究/独立参考，不直接传给 `Load`。上游文字任务使用 `Text Recognition:`；不能遗漏图像预处理或将它当纯文本语言模型运行。

### 3.3 LightOnOCR-3 0.8B

来源：[模型卡](https://huggingface.co/lightonai/LightOnOCR-3-0.8B) · [固定版本文件列表](https://huggingface.co/lightonai/LightOnOCR-3-0.8B/tree/36d8636925327c671bd8e479c517a004f7566bd9)。

```powershell
python tools/model-bench/download.py --root G:/models/maomi-bench --only lightonocr-3-0.8b
```

保存目录：`G:/models/maomi-bench/lightonocr-3-0.8b/`。

| 用途 | 文件 |
|---|---|
| 权重，1,706,030,528 B | `model.safetensors` |
| 网络与生成配置 | `config.json`、`generation_config.json` |
| 图像处理配置 | `preprocessor_config.json`、`processor_config.json` |
| tokenizer 与模板 | `tokenizer.json`、`tokenizer_config.json`、`vocab.json`、`merges.txt`、`chat_template.jinja` |
| 来源说明 | `README.md` |

Maomi 加载文件：**待 Qwen3.5 视觉、混合注意力和 tokenizer 适配及 GGUF 导出**。本轮使用 OCR-3 的 0.8B，不是早期 OCR-2 1B；不能替换权重后继续沿用另一代模型的执行计划。上游转录模式为图像加空文字提示、关闭 thinking。

### 3.4 飞桨 PP-OCRv6 文字检测和识别

在 Console 项目中引用 [Maomi.LLM.Models](https://www.nuget.org/packages/Maomi.LLM.Models)、[Maomi.LLM.Runtime.Ocr.PpOcrV6](https://www.nuget.org/packages/Maomi.LLM.Runtime.Ocr.PpOcrV6) 和 [Maomi.LLM.Runtime.Ocr.StbImageSharp](https://www.nuget.org/packages/Maomi.LLM.Runtime.Ocr.StbImageSharp)。新 ID 及检测入口需要对应源码版。将待识别的图片放在项目目录，命名为 `agenda.png`。

```csharp
using Maomi.LLM.Models;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

using var downloader = new ModelDownloader();
var det = await downloader.DownloadAsync("pp-ocrv6-tiny-det-onnx", "models");
var rec = await downloader.DownloadAsync("pp-ocrv6-small-rec-safetensors", "models");

using var detector = PpOcrV6Runtime.LoadDetector(det.EntryPath);
using var recognizer = PpOcrV6Runtime.Load(rec.EntryPath);
var page = OcrImage.Load("agenda.png");

foreach (var (box, result) in detector.Recognize(page.AsView(), recognizer))
{
    Console.WriteLine($"({box.X}, {box.Y})  {result.Text}");
}
```

已有文字行可跳过检测。Small 和 Medium 的识别 ID 分别以 `pp-ocrv6-small-rec-` 和 `pp-ocrv6-medium-rec-` 开头，可选 `onnx`、`safetensors`、`gguf-f16`、`gguf-f32`。两个检测 ID 为 `pp-ocrv6-tiny-det-onnx` 和 `pp-ocrv6-small-det-onnx`。原始 Paddle 格式的 `pp-ocrv6-small-rec` 和 `pp-ocrv6-small-det` 仍用于源模型研究。

## 4. 翻译模型

### 4.1 腾讯 HY-MT2 1.8B

源 checkpoint：[模型卡](https://huggingface.co/tencent/Hy-MT2-1.8B) · [固定版本文件列表](https://huggingface.co/tencent/Hy-MT2-1.8B/tree/2518b5470cae9c6752518a7b2d2cdbebcde2e622)。

```powershell
python tools/model-bench/download.py --root G:/models/maomi-bench --only hy-mt2-1.8b
```

保存目录：`G:/models/maomi-bench/hy-mt2-1.8b/`。

| 用途 | 文件 |
|---|---|
| 原始权重，4,077,072,784 B | `model.safetensors` |
| 网络与生成配置 | `config.json`、`generation_config.json` |
| tokenizer 与模板 | `tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json`、`chat_template.jinja` |
| 来源/许可 | `README.md`、`README_CN.md`、`LICENSE.txt` |

**如果只准备 GGUF 候选，可以另外选择官方 Q8_0 版本**：[固定版本文件列表](https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF/tree/6c541cd9ceb0f6ae60efb2c29fb597a498203db1) · [下载 Hy-MT2-1.8B-Q8_0.gguf](https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF/resolve/6c541cd9ceb0f6ae60efb2c29fb597a498203db1/Hy-MT2-1.8B-Q8_0.gguf?download=true)。文件为 1,908,528,192 B，SHA-256：

```text
5c3fe0b1408a5ceb0143184ef247b11b579c525f4b02b060e6c851bb76fef1a4
```

注意：上面的 `--only hy-mt2-1.8b` 下载的是**源 checkpoint**，不会自动下载这个独立 GGUF 仓库。本机此前的 Q8 文件在 `G:/models/hy-mt2-1.8b/Hy-MT2-1.8B-Q8_0.gguf`，与本轮统一下载目录分开。

Maomi 加载文件：官方 Q8_0 是**待适配候选**，尚未验证为本引擎可执行文件。需要 HY 架构、tokenizer、提示模板和生成支持，不能把它传给 `CreateJevSession` 或 Marian 会话。GGUF 格式和 Q8_0 存储支持本身不能替代这些实现。

### 4.2 NLLB-200 distilled 600M

来源：[模型卡](https://huggingface.co/facebook/nllb-200-distilled-600M) · [固定版本文件列表](https://huggingface.co/facebook/nllb-200-distilled-600M/tree/f8d333a098d19b4fd9a8b18f94170487ad3f821d)。

```powershell
python tools/model-bench/download.py --root G:/models/maomi-bench --only nllb-200-distilled-600m
```

保存目录：`G:/models/maomi-bench/nllb-200-distilled-600m/`。

| 用途 | 文件 |
|---|---|
| 权重，2,460,457,927 B | `pytorch_model.bin` |
| 网络与生成配置 | `config.json`、`generation_config.json` |
| tokenizer 与语言标记 | `sentencepiece.bpe.model`、`tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json` |
| 来源/许可声明 | `README.md`，模型卡声明 CC-BY-NC-4.0 |

Maomi 加载文件：**尚无对应 Maomi GGUF 和可执行 profile**。需要 NLLB encoder-decoder、SentencePiece/语言 ID 和生成策略。英中参考设置为 `eng_Latn` → `zho_Hans`；不能使用 Marian 的词表或源语言前缀替换。

### 4.3 Marian OPUS 英文 → 简体中文

来源：[模型卡](https://huggingface.co/Helsinki-NLP/opus-mt-en-zh) · [固定版本文件列表](https://huggingface.co/Helsinki-NLP/opus-mt-en-zh/tree/408d9bc410a388e1d9aef112a2daba955b945255)。

```powershell
python tools/model-bench/download.py --root G:/models/maomi-bench --only opus-mt-en-zh
```

保存目录：`G:/models/maomi-bench/opus-mt-en-zh/`。

| 用途 | 文件 |
|---|---|
| 原始权重，312,087,009 B | `pytorch_model.bin` |
| 网络/生成配置 | `config.json`、`generation_config.json` |
| 分词与 ID 映射 | `source.spm`、`target.spm`、`vocab.json`、`tokenizer_config.json` |
| 来源信息 | `metadata.json`、`README.md` |

本机开发资产已另外导出：

| Maomi 自定义文件 | 本机路径 | 字节数 |
|---|---|---:|
| F16 | `artifacts/models/opus-mt-en-zh/maomi-marian-en-zh-f16.gguf` | 159,865,952 |
| Q8_0 | `artifacts/models/opus-mt-en-zh/maomi-marian-en-zh-q8_0.gguf` | 87,377,792 |

这两个文件是本项目**本地研究导出**，不在上游 Hugging Face 仓库里，也没有在本文提供虚构的 GitHub 下载地址。哈希、tokenizer 嵌入方式及生成契约见 [Marian 冻结合同](translation-reference.md)。

Maomi 目标加载文件是上述自定义 GGUF，但**当前 Marian 的可执行 profile 尚未完成**。源模型的 `pytorch_model.bin` 不直接加载；现成 F16/Q8_0 文件能够被解析也不表示可以创建翻译会话。本机研究导出程序不是面向任意模型的通用转换器，不能套用到 HY-MT2 或 NLLB。

## 5. 文本决策模型

### 5.1 JevEmbed Qwen3 Embedding 0.6B

来源：[模型卡](https://huggingface.co/HIT-TMG/JevEmbed-Qwen3-Embedding-0.6B) · [固定版本文件列表](https://huggingface.co/HIT-TMG/JevEmbed-Qwen3-Embedding-0.6B/tree/e4a71aacd9b47ae6106fe57b7bf1c39992dc7ab1)。

```powershell
python tools/model-bench/download.py --root G:/models/maomi-bench --only jevembed-qwen3-0.6b
```

保存目录：`G:/models/maomi-bench/jevembed-qwen3-0.6b/`。

| 用途 | 文件 |
|---|---|
| 已合并权重，2,383,139,480 B | `model.safetensors` |
| 网络/tokenizer | `config.json`、`tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json`、`added_tokens.json`、`vocab.json`、`merges.txt` |
| SentenceTransformers/池化 | `modules.json`、`config_sentence_transformers.json`、`sentence_bert_config.json`、`1_Pooling/config.json` |
| 决策提示与评分规则 | `jevembed.yaml` |
| 来源信息 | `MERGE_MANIFEST.json`、`README.md` |

下载的是合并权重，日常参考推理不必再下载并叠加 `lora/adapter_model.safetensors`。池化使用该版本发布的 last-token 配置，决策规则按 `jevembed.yaml` 保留。

使用 `JevEmbedRuntime.Load` 直接加载固定版本的 `model.safetensors`，保留 `config.json` 和 `tokenizer.json`。推理使用 C# 实现。

### 5.2 JevEmbed KaLM Mini v2.5

来源：[模型卡](https://huggingface.co/HIT-TMG/JevEmbed-KaLM-Embedding-V2.5) · [固定版本文件列表](https://huggingface.co/HIT-TMG/JevEmbed-KaLM-Embedding-V2.5/tree/f23f17857e6a55b164eab868ce21e8a57970371a)。

```powershell
python tools/model-bench/download.py --root G:/models/maomi-bench --only jevembed-kalm-mini
```

保存目录：`G:/models/maomi-bench/jevembed-kalm-mini/`。

| 用途 | 文件 |
|---|---|
| 已合并权重，1,976,161,736 B | `model.safetensors` |
| 网络/tokenizer | `config.json`、`tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json`、`added_tokens.json`、`vocab.json`、`merges.txt` |
| 发布的双向编码实现 | `modeling.py` |
| SentenceTransformers/均值池化 | `modules.json`、`config_sentence_transformers.json`、`sentence_bert_config.json`、`1_Pooling/config.json` |
| 决策提示与评分规则 | `jevembed.yaml` |
| 来源信息 | `MERGE_MANIFEST.json`、`README.md` |

`config.json` 中的自定义实现绑定到 `modeling.py`，不能删除该文件后换成默认因果 Qwen2 运行，再把不同输出视作同一模型结果。这里同样使用合并权重，无需重复叠加 LoRA。

使用 `JevEmbedRuntime.Load` 直接加载固定版本的 `model.safetensors`。双向编码和均值池化均由 C# 实现。

### 5.3 JevOS v4：GGUF 与 OpenVINO 是两条不同使用路径

来源：[模型卡](https://huggingface.co/feder-cr/jev) · [固定版本文件列表](https://huggingface.co/feder-cr/jev/tree/95575aec49b6e90a30c94fef3d59b315dd060780)。

```powershell
# 本轮参考评测清单同时下载 GGUF 和 OpenVINO 文件
python tools/model-bench/download.py --root G:/models/maomi-bench --only jevos-v4
```

**为 Maomi 准备的 GGUF 候选**：[下载 jevos-v4-q8_0.gguf](https://huggingface.co/feder-cr/jev/resolve/95575aec49b6e90a30c94fef3d59b315dd060780/jevos-v4-q8_0.gguf?download=true)，942,872,288 B，保存在 `G:/models/maomi-bench/jevos-v4/`，SHA-256：

```text
7fbb74c20533447d9d01a6642315badf112229551eb48192ff7047e64e5cc76c
```

**官方 OpenVINO 参考服务器**另使用以下目录，只有使用该参考实现才需要这一组文件：

```text
jevos-v4/model/
  model.json
  openvino_model.bin
  openvino_model.xml
  tokenizer.gguf
  tokenizer.json
```

`openvino_model.bin` 为 683,213,388 B。它与 XML、tokenizer 必须成套；这些文件不传给 Maomi 的 `ModelLoader.Load`，也不作为 Maomi 的推理后端。参考服务器运行方式在上游模型卡中，模型本身和参考服务器可执行程序是两种不同下载。

Maomi 当前检查：本轮默认 GGUF 读取策略在 `tokenizer.ggml.tokens` 处触发 **`LimitExceeded`（metadata/directory allocation budget exceeded）**。这不是下载哈希失败；架构和计算尚未完成验证。扩大读取额度也不能代替模型执行与决策头的实现，不能把这份文件交给 `CreateJevSession`。

## 6. 下载后怎样交给 Maomi

### 6.1 CLI：先检查 GGUF 的实际能力

在 CPU runtime 能完整构建的版本上，从项目根目录运行：

```powershell
dotnet build Maomi.LLM.slnx -c Release

# 已验证的事件参考 GGUF，属于可运行样例
dotnet run --project src/Maomi.LLM.Cli -c Release --no-build -- inspect tests/fixtures/jev/maomi-jev-reference.gguf --json

# 本轮 JevOS 候选；当前会报告读取额度限制，不能把非零退出当作成功
dotnet run --project src/Maomi.LLM.Cli -c Release --no-build -- inspect G:/models/maomi-bench/jevos-v4/jevos-v4-q8_0.gguf --json
```

只有 JSON 中的 `format=Valid`、`architectureStatus=Supported`、`compute=Supported` 同时满足，才继续 `Load`。CLI 的 `inspect` 与 ben 清单模式的退出码语义不同：CLI 非零表示拒绝/限制；ben 默认退出 0 可以只表示资产与能力扫描完成。

`inspect` 已按内容识别 safetensors，并区分容器合法与架构/计算支持；未实现架构返回 `UnsupportedArchitecture`，不能解读成模型质量结果。统一源资产和能力检查也可用 ben：

```powershell
dotnet run --project benchmarks/Maomi.LLM.Benchmarks -c Release -- --catalog G:/models/maomi-bench/catalog.lock.json --model-root G:/models/maomi-bench --json artifacts/community-reference/results/maomi-catalog.json
```

若只用 `--only` 下载部分模型，全清单扫描会把其他模型列为缺失，这是预期行为；它不会自动下载缺失文件。CI 要求所有清单模型都可执行时，在 ben 命令后增加 `--require-executable true`，不支持返回 3，资产错误返回 1。

### 6.2 C#：检查、加载、创建正确类型的会话

当前可从源码引用 Core 和所需模块，或使用六个独立的本地 NuGet 包；[显式组合契约](../runtime-modules.md)。十个候选的支持状态保持本文限定。项目引用示例：

```powershell
dotnet new console --framework net11.0 --output examples/ModelLoadDemo
dotnet add examples/ModelLoadDemo/ModelLoadDemo.csproj reference src/Maomi.LLM.Runtime/Maomi.LLM.Runtime.csproj src/Maomi.LLM.Runtime.Jev/Maomi.LLM.Runtime.Jev.csproj
```

将示例项目的 `Program.cs` 替换为下面代码；在仓库根目录运行 `dotnet run --project examples/ModelLoadDemo -c Release`。这里使用**事件参考模型**演示真实 API，不承诺十个候选已有对应会话。

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Models.Jev;

string modelPath = Path.GetFullPath("tests/fixtures/jev/maomi-jev-reference.gguf");
var adapters = new ModelAdapterRegistry(JevRuntime.Adapter);
ModelLoader loader = new(adapters: adapters);
using var cpuScheduler = loader.CpuScheduler;

ModelDescriptor descriptor = loader.Inspect(modelPath);
if (descriptor.Capability.Format != FormatStatus.Valid ||
    descriptor.Capability.Architecture != SupportStatus.Supported ||
    descriptor.Capability.Compute != SupportStatus.Supported)
{
    foreach (var issue in descriptor.Capability.Issues)
        Console.Error.WriteLine($"{issue.Code}: {issue.Message}");
    throw new InvalidOperationException("该文件未通过当前 Runtime 的可执行能力检查。");
}

using LoadedModel model = loader.Load(modelPath);
using JevSession session = model.CreateJevSession();
JevResult result = session.Run(new sbyte[16], "example.txt");
Console.WriteLine(string.Join(", ", result.Scores));
```

以后其他模型的 profile 验收后，统一沿用 `Inspect → Load`，再使用它**实际提供并验收的任务会话**。OCR、翻译和文本决策的输入、分词、前后处理各不相同；本文不虚构尚未完成的 `CreateOcrSession`、`CreateTranslationSession` 或通用文本决策接口。仅替换 `modelPath` 后继续调用 `CreateJevSession` 是错误用法。

同一份权重可以由同一个 `LoadedModel` 共享；独立请求/事件流按具体会话契约使用不同 session。先结束 session，再释放 model 和调度器。模型目录部署到服务器的固定可读位置，保持文件与已验收版本一致；模型不必放在源码目录。

## 7. 如何查验下载、评测与后续支持状态

- 源版本与模型 ID：[catalog.json](../../tools/model-bench/catalog.json)。
- 完整下载/校验实现：[download.py](../../tools/model-bench/download.py)。
- 评测口径、参考框架与原生引擎的区别：社区模型评测说明（本地资料）。
- 本机已有评测：结果汇总（本地资料）。结果文件属于本机开发产物；其他机器应自行复跑，不假设这些大文件已随源码分发。
- 原生固定模型协议：[JEV](jev-reference.md)、[Marian](translation-reference.md)、[MiniLM](embedding-reference.md)、[PP-OCRv4 rec](ocr-rec-reference.md)、[PP-OCRv4 det](ocr-det-reference.md)。这些开发合同及 MiniLM 的开发进展不自动代表本轮十个候选已可执行。

更新某个模型的使用文档时，应同时核对：固定版本和文件名、实际 GGUF profile、当前源码提供的会话 API、`inspect` 结果以及该模型的原生正确性与性能验收。这样读者下载指定文件后，得到的是可复现的使用方法。

## 社区决策固定资产与原始加载

模型位于现有 `G:/models/maomi-bench`，无需重复下载有效文件。v4/v5 分别使用各自目录的 `jevos-v4-q8_0.gguf` / `jevos-v5-q8_0.gguf`。Verdict 可直接把 Load 路径设为 `verdict-small/model.safetensors`，同目录必须保留原 config.json/tokenizer.json。Watt 可直接加载 `watt-flash-0.1/model.safetensors`，使用 WattFlashRuntime.CreateEngineOptions（显式 backbone/config.json），保留 watt_config.json、backbone/config.json 和 tokenizer/tokenizer.json。native 固定 profile 强制核对原始完整文件及 companion digest，拒绝任意 checkpoint；原有各自 `*-maomi-f32.gguf` 保留。

两种容器均使用相同生产 Core task API。原始/派生文件 SHA、来源 revision、可选 ExpectedModelSha256 检查、信任根与本轮实际包资格见集中报告（本地资料）及证据清单；metadata 来源字段不等于文件验签。CLI 见[调用说明](community-decision-cli.md)。
