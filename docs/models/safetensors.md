# Safetensors 原生加载

从 `0.1.0-beta.3` 起，下面六个模型支持直接加载原始权重。将[模型目录](../../src/Maomi.LLM.Models/catalog.json)中指定的单文件 Safetensors 和配套文件放在同一目录，传入主文件路径或目录即可。

| 模型 ID | 模型入口 | 权重 | 除 config.json 外的必需文件 |
| --- | --- | --- | --- |
| `jevembed-kalm-mini`、`jevembed-qwen3-0.6b` | JevEmbedRuntime.Load | F32 | tokenizer.json |
| `hy-mt3-1.8b` | HunyuanTranslationRuntime.Load | BF16 | tokenizer.json |
| `index-translate-2b` | IndexTranslateRuntime.Load | BF16 文本部分 | tokenizer.json、tokenizer_config.json |
| `plamo-3-translate-0.8b` | PlamoTranslationRuntime.Load | BF16 | tokenizer.jsonl |
| `small100` | M2M100TranslationRuntime.Load | F32 | sentencepiece.bpe.model、vocab.json |

```csharp
using Maomi.LLM.Models;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;

using var downloader = new ModelDownloader();
var file = await downloader.DownloadAsync("hy-mt3-1.8b");
using var translator = HunyuanTranslationRuntime.Load(file.EntryPath);
Console.WriteLine(translator.Translate("The server uses TCP port 8080."));
```

上述六个入口校验固定版本的文件摘要。启动时会读取完整权重进行 SHA-256 校验，推理时直接映射原文件，位置表在内存中生成。加载不执行仓库中的 Python 文件，也不写入转换文件。建议复用已加载的实例。旧的 Maomi 导出格式继续可用。分片文件、任意微调版本和其他同架构模型不在这次支持范围内。

## 直接运行 MiniLM

引用 `Maomi.LLM.Runtime`、`Maomi.LLM.Runtime.Embedding` 与 `Maomi.LLM.Runtime.Embedding.MiniLM`。同一个目录内提供以下四个文件：

- `model.safetensors`：MiniLM 原始 F32 权重，含 `embeddings.position_ids`。
- `config.json`、`tokenizer.json`、`vocab.txt`：与 [MiniLM 固定源资产清单](../../tools/model-export/minilm_source.json)一致。

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;

var loader = new ModelLoader(
    new EngineOptions { MaxControlledBytes = 512L * 1024 * 1024 },
    adapters: new ModelAdapterRegistry(MiniLmEmbeddingRuntime.Adapter));

using var model = loader.Load("G:/models/all-MiniLM-L6-v2/model.safetensors");
// 也可传入包含 model.safetensors 的目录。
using var session = model.CreateMiniLmEmbeddingSession();
var result = session.Run("hello world");
Console.WriteLine(result.Vector.Count); // 384
```

当前原生 profile 为 `maomi.minilm-l6-v2.safetensors.f32.v1`，最长 256 tokens。配置、分词器和词表按既有参考版本的完整字节 SHA-256 验证，改变配置内容或序列化方式也会被拒绝；这保证现有分词与推理契约没有被未经验证的配置改变。权重按名称、dtype、shape、范围验证，位置 ID 通过有界读取验证为 0–511；不会为了验证格式而扫描全部浮点权重。权重来源真实性仍需调用方按资产清单核对 SHA。

Core 默认 64 MiB 预算不足以加载该 F32 模型并建立会话，示例 512 MiB 是显式受控预算，不是最低 RAM 声明。原生模型当前受控 resident 计量为 100,980,968 B，包含保守的独立词表常量额度；OS 映射、工作集和 CLR 开销另计。

## 格式与架构分别支持

| 范围 | 当前行为 |
|---|---|
| 单文件 safetensors | 读取头部长度、UTF-8 JSON、metadata、tensor dtype/shape/offset；检查重复键、溢出、越界、重叠、空洞和未索引尾部 |
| dtype 目录 | F32/F16/BF16/F64、I8/I16/I32/I64、U8/U16/U32/U64、BOOL、F8_E4M3/F8_E5M2/F8_E8M0；未知或其他 packed dtype 返回 `UnsupportedTensorType` |
| 标量、零维大小 | 允许 rank-0 标量和带零维度的空张量；具体模型仍须满足自身 schema |
| MiniLM-L6-v2 F32 | 已实现原生推理；与既有 F32 GGUF 使用相同 C# 内核和分词器 |
| F16/BF16/FP8 原生推理 | 目录可读，不代表 MiniLM 或其他架构已实现这些 dtype 的计算 |
| 已注册的 JevEmbed、混元、IndexTranslate、PLaMo 和 SMALL-100 | 匹配上表中的版本与配套文件时可以加载。IndexTranslate 只绑定语言模型张量 |
| 未注册模型适配器 | 即使文件格式合法也会报告 `UnsupportedArchitecture` |
| 分片 / index.json | 本轮明确返回 `UnsupportedSplitModel`；不自动下载、合并或转换 |

采用 [safetensors 格式规范](https://github.com/huggingface/safetensors/blob/main/README.md#format)：8 字节 little-endian 头部长度、UTF-8 JSON、相对于 payload 的 offset，权重按行主序存储。默认头部上限 512 KiB、tensor 数 16384、rank 32、config 64 KiB，可通过 `EngineOptions.SafetensorsReadLimits` 调整；解析分配先计入预算。独立 `SafetensorsReader.Read` 使用同样的结构限制，但调用方负责自己的内存准入。

## SDK 与扩展协议

`ModelLoader` 按内容识别 GGUF/safetensors，保留原句柄用于校验和映射。`ModelDescriptor.FileFormat` 区分容器；safetensors 的 `FileVersion` 为 null。CLI JSON 新增 `fileFormat` 和 tensor 的 `sourceDtype`，保留既有字段。

为保持现有 adapter/lease 接口兼容，目录类型仍叫 `GgufDocument` / `GgufTensorInfo`，但 `FileFormat` 表示真实格式。`Dimensions` 统一为连续维在前：源 shape `[rows, cols]` 对应 `[cols, rows]`，没有改写 payload；原 dtype 保存在 `SourceDtype`。其他 dtype 的内部 type ID 不作为 GGML 格式编号使用，调用方应查看 `SourceDtype`。

宿主必须显式注册模型模块。模块通过 `ModelAdapter.SafetensorsModelType` 声明可识别的 Hugging Face `config.json.model_type`，注册表拒绝重复。源 metadata 中伪造的 `general.architecture` / `maomi.profile` 不参与源架构选择。验证 callback 用 `ModelValidationContext.ReadCompanionFile` 读取同目录 basename；路径穿越、文件大小和累计分配受限，拒绝 companion symlink/reparse 文件，callback 结束后接口失效。MiniLM 在 adapter 验证额度内读取固定 sidecar，不把模型业务逻辑引入 Core。

对较大的分词器文件，适配器可以用 `ModelCompanion` 固定相对路径、字节数和 SHA-256。验证时调用 `ModelValidationContext.VerifyCompanion` 流式检查文件，模型描述符无需持有整个词表。构造模型常量时再调用 `ModelLoadContext.ReadCompanion`，在常量预算内读取并复核实际使用的字节。检查后替换同名同大小的文件也会被拒绝。具体模型的词表解析、位置编码和提示模板仍由各自的模型包负责。

`ParseReservationBytes` 保留 GGUF 的原有初始准入额度，`SafetensorsParseReservationBytes` 表示 safetensors 解析额度；识别容器后原子调整同一 reservation，再增加 adapter 的验证额度，最终转为 resident 计量。失败、取消、映射错误和关闭沿用既有回滚与 lease 生命周期。

```powershell
dotnet run --project src/Maomi.LLM.Cli -c Release -- inspect artifacts/models/embedding/model.safetensors --json
dotnet run --project tests/Maomi.LLM.Runtime.Tests -c Release -- --suite safetensors --fixtures tests/fixtures
dotnet run --project tests/Maomi.LLM.RealModel.Tests -c Release -- --suite safetensors-embedding --assets artifacts/model-research --models artifacts/models
```

验收与复跑记录见 Safetensors 验证（本地资料）。

## 社区决策固定原始容器更新（2026-12-09）

Verdict Small 已直接加载固定原始 F32 safetensors；Watt Flash 已直接加载固定原始混合 BF16/F32 safetensors，BF16 投影使用 Core 有界 tile。两个系列强制检查完整原始文件 SHA256、companion SHA、tensor 名称、shape 和原始 dtype；这不扩展到任意 checkpoint。原 F32 GGUF 路径保留。

`EngineOptions.SafetensorsConfigFile` 支持宿主显式指定安全相对路径，Watt 使用 `backbone/config.json`。companion 读取支持受限嵌套目录，拒绝 traversal、绝对路径及 reparse 子路径；不从任意 metadata 选择文件。可选 `ExpectedModelSha256` 提供同一模型句柄上的完整性校验，固定 native profile 另有强制摘要校验。信任预期摘要的来源仍由部署方决定。

固定资产、公开 API、取消与所有权，以及本轮实际 JIT/AOT 和包资格见 集中报告（本地资料）。上方早期矩阵保留原验收范围。
