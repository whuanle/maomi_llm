# 嵌入模型支持矩阵与索引升级

[模型目录](../../src/Maomi.LLM.Models/catalog.json)中 `Embedding` 组共 12 款，全部能从原始 `model.safetensors` 加载。下表的上限按当前实现实际接收的总词元数计算，已包含角色前缀和特殊标记。正文栏给出未加前缀的最大内容词元数。模型配置文件中的位置表长度不能代替这个上限。

## 向量定义

所有模型返回 FP32 向量。表中精度指 Safetensors 中的浮点权重，部分文件另含 I64 位置缓冲。F16、BF16 先展开为 FP32 再计算。池化列按执行顺序排列，均值覆盖该句的所有有效位置，包含实际加入的特殊标记。聚合时可用双精度中间量。

| 目录 ID | 权重 | 层 × 查询头 | 输出维度 | 总长 / 正文 | 分词及首尾 ID | 位置与注意力 | 池化与归一化 |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| `bge-small-zh-v1.5` | F32 | 4 × 8 | 512 | 512 / 510 | WordPiece 101/102 | 绝对、双向 | CLS → L2 |
| `bge-small-en-v1.5` | F32 | 12 × 12 | 384 | 512 / 510 | WordPiece 101/102 | 绝对、双向 | CLS → L2 |
| `e5-small-v2` | F32 | 12 × 12 | 384 | 512 / 510 | WordPiece 101/102 | 绝对、双向 | 均值 → L2 |
| `gte-small` | F16 | 12 × 12 | 384 | 512 / 510 | WordPiece 101/102 | 绝对、双向 | 均值 → L2 |
| `minilm-l6-v2` | F32 | 6 × 12 | 384 | 256 / 254 | WordPiece 101/102 | 绝对、双向 | 均值 → L2 |
| `multilingual-e5-small` | F32 | 12 × 12 | 384 | 512 / 510 | Unigram 0/2 | 绝对、双向 | 均值 → L2 |
| `paraphrase-multilingual-MiniLM-L12-v2` | F32 | 12 × 12 | 384 | 128 / 126 | Unigram 0/2 | 绝对、双向 | 均值 → L2 |
| `all-mpnet-base-v2` | F32 | 12 × 12 | 768 | 384 / 382 | WordPiece 0/2 | 绝对 + 相对偏置、双向 | 均值 → L2 |
| `granite-embedding-small-english-r2` | BF16 | 12 × 12 | 384 | 512 / 510 | 字节 BPE 50281/50282 | RoPE、全局与局部双向交替 | 最终层归一化 → CLS → L2 |
| `nomic-embed-text-v1.5` | F32 | 12 × 12 | 768 | 512 / 510 | WordPiece 101/102 | RoPE、双向 | 均值 → 全宽 LayerNorm → L2 |
| `jevembed-kalm-mini` | F32 | 24 × 14 | 896 | 1024 / 1023 | 字节 BPE，仅尾 151643 | RoPE、双向 GQA，2 个 KV 头 | 最终 RMSNorm → 均值 → 两次 L2 |
| `jevembed-qwen3-0.6b` | F32 | 28 × 16 | 1024 | 1024 / 1023 | 字节 BPE，仅尾 151643 | RoPE、因果 GQA，8 个 KV 头 | 最终 RMSNorm → EOS → 两次 L2 |

- [Bert](../../src/Maomi.LLM.Runtime.Embedding.Bert/BertWordPieceTokenizer.cs) 与 [MiniLM](../../src/Maomi.LLM.Runtime.Embedding.MiniLM/BertWordPieceTokenizer.cs) 处理控制字符、空白、汉字边界及标点。中文 BGE 保留大小写与重音，另四款转小写并去重音。每句绝对位置从 0 计，类型 ID 为 0，文本中的字面量 `[PAD]` 仍占有效位置。无补齐行，合批时句子之间互不可见。
- [Encoders 分词](../../src/Maomi.LLM.Runtime.Embedding.Encoders/EncoderTokenizer.cs)读取固定 `tokenizer.json`。两个多语模型使用预编译字符映射及 Unigram，多语 MiniLM 先按 Unicode 空白分词，多语 E5 将空格处理成 `▁`，绝对位置和类型 ID 与 BERT 相同。MPNet 与 Nomic 采用小写、去重音的 WordPiece，Granite 在字节 BPE 前执行 NFC。
- [Encoders 前向](../../src/Maomi.LLM.Runtime.Embedding.Encoders/EncoderMath.cs)中 MPNet 的非填充位置从 2 开始，ID 1 对应位置 1 且不递增，另按方向和距离分 32 个相对偏置桶。Granite 从第 0 层计，0、3、6、9 层全局注意力的 RoPE 基数为 80000，其余层为 10000，窗口含当前位置及左右各 64 个位置。Nomic 的基数为 1000，类型 ID 为 0，均值后先对完整 768 维做 LayerNorm，ε = 1e−5。
- [JevEmbed 分词](../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/QwenTokenizer.cs)先剥离首尾空白，普通片段做 NFC 与字节 BPE，保留前 1023 个内容词元，始终追加 EOS。不要自己再补 EOS。[前向](../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/JevEmbedModel.cs)使用从 0 起的位置，RoPE 基数为 1000000。KaLM 每头宽 64，Qwen3 每头宽 128 并对 Q/K 做头内归一化。Qwen3 末层只计算最后一个查询时，位置仍为原来的 `n−1`，保留全部 K/V。

## 调用入口、指令与合批

包名均以 `Maomi.LLM.Runtime.Embedding.` 开头。下表给出实现包后缀和公开加载类，调用 `类名.Load(path, options)` 后复用 `Run(text)`。`Raw` 为默认值，表中列出的前缀只在明确选择 `Query`、`Passage` 后生效，双引号用于标明末尾空格。Web 栏为该目录 ID 的服务端调度方式，HTTP 每次均提交单条原文。

| 目录 ID | 包 | 公开类 | Query / Passage 自动添加 | C# 显式批次 | Web |
| --- | --- | --- | --- | --- | --- |
| `bge-small-zh-v1.5` | Bert | `BgeEmbeddingRuntime` | `"为这个句子生成表示以用于检索相关文章："` / 无 | `BertBatch` | 动态合批 |
| `bge-small-en-v1.5` | Bert | `BgeEmbeddingRuntime` | `"Represent this sentence for searching relevant passages: "` / 无 | `BertBatch` | 动态合批 |
| `e5-small-v2` | Bert | `E5EmbeddingRuntime` | `"query: "` / `"passage: "` | `BertBatch` | 动态合批 |
| `gte-small` | Bert | `GteEmbeddingRuntime` | 无 / 无 | `BertBatch` | 动态合批 |
| `minilm-l6-v2` | MiniLM | `MiniLmEmbeddingRuntime` | 无角色参数 | `MiniLmBatch` | 动态合批 |
| `multilingual-e5-small` | Encoders | `MultilingualE5EmbeddingRuntime` | `"query: "` / `"passage: "` | 单条 | 单条 |
| `paraphrase-multilingual-MiniLM-L12-v2` | Encoders | `MultilingualMiniLMEmbeddingRuntime` | 无 / 无 | 单条 | 单条 |
| `all-mpnet-base-v2` | Encoders | `MpNetEmbeddingRuntime` | 无 / 无 | 单条 | 单条 |
| `granite-embedding-small-english-r2` | Encoders | `GraniteEmbeddingRuntime` | 无 / 无 | 单条 | 单条 |
| `nomic-embed-text-v1.5` | Encoders | `NomicEmbeddingRuntime` | `"search_query: "` / `"search_document: "` | 单条 | 单条 |
| `jevembed-kalm-mini` | JevEmbed | `JevEmbedRuntime` | 无角色参数 | 单条 | 单条 |
| `jevembed-qwen3-0.6b` | JevEmbed | `JevEmbedRuntime` | 无角色参数 | 单条 | 单条 |

例如，下面的 E5 查询与 Web 原文 `"query: reset a password"` 对应。若要向量化文档，改用 `Passage` 会话，传入不带前缀的文档。

```csharp
using Maomi.LLM.Runtime.Models.Embedding.Bert;
using Maomi.LLM.Runtime.Models.Embedding.E5;

using var encoder = E5EmbeddingRuntime.LoadPacked(path, new BertEmbeddingOptions
{
    Role = EmbeddingTextRole.Query,
    RejectTruncation = true
});
var result = encoder.Run("reset a password");
Console.WriteLine($"{result.TokenCount} tokens, {result.Vector.Count} dimensions");
```

- Bert 使用 `BertEmbeddingOptions.Role` 与 `EmbeddingTextRole`。Encoders 使用 `EncoderOptions.Role` 与 `EncoderTextRole`。MiniLM 和 JevEmbed 使用 `EmbeddingSessionOptions`。两款 JevEmbed 的任务提示来自上游仓库 `jevembed.yaml`，此处只编码调用者提供的文本，无自动任务模板。[对照脚本](run.py)在送入各引擎之前统一渲染角色，所以 C# 调用保持默认角色。
- 四个包均验证 Unicode 和 65536 字节的 UTF-8 输入上限。使用角色时须为拼接后的文本留足空间。超过词元上限默认从右侧截断并保留尾标记，[Run 结果](../../src/Maomi.LLM.Runtime.Embedding/Models/Embedding/EmbeddingResult.cs)包含 `Vector`、`TokenCount` 与 `Truncated`。开启 `RejectTruncation` 后超限失败。字节限制和非法输入不会因允许词元截断而放宽。
- 以 `LoadedModel` 创建同步会话，如 `model.CreateMultilingualE5EmbeddingSession(options)`。前十款还提供 `InferenceRuntime` 会话，如 `runtime.CreateBgeEmbeddingSession(model, options)`。JevEmbed 用 `model.CreateJevEmbedSession(options)`，并发时各借一个独占会话。所有模型的查询之间都不共享 KV 或正文工作区。
- 仅前五款提供 `runtime.CreateBgeBatchSession`、`CreateE5BatchSession`、`CreateGteBatchSession` 或 `CreateMiniLmBatchSession`。每批 2–8 条，同一会话共用一套角色选项。调用时快照输入，依序返回独立结果。整句装不进当前 512 或 256 词元工作区时先完成已有各句，再处理下一组。严格模式下其中一句超长，整批失败。示例见 [Bert](../../src/Maomi.LLM.Runtime.Embedding.Bert/README.md) 与 [MiniLM](../../src/Maomi.LLM.Runtime.Embedding.MiniLM/README.md)。
- [Web 入口](../../src/Maomi.LLM.Web/Inference.cs) `POST /v1/embeddings` 只接受非空白、至多 8192 个 UTF-16 单元的 `input` 字符串，无自动角色。响应正文含模型和向量，通过 `X-Maomi-Tokens` 与 `X-Maomi-Truncated` 核对实际长度。动态合批只收同一模型代次的已到达短句，单条估算上限 128，总长上限 512 或 256，长度平方和至多 32768，无主动等待。另七款共用有界队列，按单条执行。[调度与取消语义](web.md)另有测试。

## 快速路径、回退与内存

[注册表](../../src/Maomi.LLM.Runtime/Extensibility/ModelAdapterRegistry.cs)要求每个 Safetensors `model_type` 唯一。多个 `bert` 家族应各建一个 `ModelLoader`，同架构普通和快速适配器也要分开注册。使用同一个 `MemoryBudget` 时，所有加载器的内存、会话、计算及计算队列容量须匹配。下表是便捷 `Load` 的受控内存上限和模型常量策略，测量真实工作集时还要计入映射驻留、GC、线程、输入与各在途工作区。

| 包 | Load 上限 | 启用条件和常量预算 |
| --- | ---: | --- |
| Bert | 512 MiB | `LoadPacked` 或同时使用 `PackedAdapter` 和 `CpuKernels.AllowFp32Accumulation = true`。中文 BGE 在原有 16 MiB 常量外另预留 48.25 MiB，另三款各另预留 81.25 MiB。 |
| MiniLM | 512 MiB | 同样提供 `LoadPacked` 和 `PackedAdapter`。四种源格式均另预留 40.75 MiB。F16、Q8_0 重排后按 FP32 读取。 |
| Encoders | 2 GiB | 用普通 `Adapter` 注册，自建加载器开启 `AllowFp32Accumulation`。在原有 384 MiB 常量预算内分配面板，两个多语模型各 81 MiB，Granite 108 MiB，MPNet 324 MiB，Nomic 369 MiB。Granite 和 Nomic 各有 128 KiB 旋转表。MPNet 按相对距离另存 36,816 字节偏置。 |
| JevEmbed | 4 GiB | `Qwen2Adapter` 或 `Qwen3Adapter`，模型常量预算 256 MiB。沿用原映射和按需 SIMD 投影。开启 FP32 且支持 AVX2/FMA 时，从 32 词元起按 KV 头打包，详见[分组查询](round2/jev.md)。第三轮从 128 词元起为宽前馈下投影加入[局部重排](round3/jev.md)。 |

[Bert 与 MiniLM](../../src/Maomi.LLM.Runtime.Embedding.Shared/BertPackedWeights.cs)按 `层数 × 12 × 隐藏宽度² × 4 + 256 KiB` 提前预留，逐矩阵首次使用时构建。[Encoders](../../src/Maomi.LLM.Runtime.Embedding.Encoders/EncoderPanels.cs)的 768 维模型缓存 Q/K/V、注意力输出、上投影和下投影，保留 Nomic 独立门控矩阵的原始访问方式。第一轮未重排下投影，面板为 216 MiB。第二轮全局注意力从 8 词元起使用分块内核，包含 MPNet。Granite 的 Wi 共用槽位，两组切片均缓存。上述面板只在 [UsesFp32Fma](../../src/Maomi.LLM.Runtime/Execution/CpuKernelDispatch.cs) 成立时使用。自动模式下缺少 AVX2 或 FMA 将绕过面板，已选 `PackedAdapter` 的额外预留仍保留。显式要求不存在的指令集会报错。内存不足时改用普通适配器重新加载，服务不会自动降级重试。

[Web 调度器](../../src/Maomi.LLM.Web/EmbeddingDispatcher.cs)默认 `MAOMI_EMBEDDING_PACKED=0`，开启设为 1。默认计算许可数取处理器数与 4 的较小值，1 个工作者，最多 8 条合批，等待队列 32 条，排队超时 5000 ms，嵌入模型共享 12288 MiB 受控额度。第二轮默认开启多工作者[分批与会话复用](round2/web.md)，`MAOMI_EMBEDDING_BALANCE=0` 可恢复原收集上限。[第三轮](round3/web.md)提供可选的长文让行阈值，缺省不增加让行。切换部署时同时核实加载配置与本机 ISA。包内实现和验证分别见 [Bert、MiniLM](bert.md) 及 [Encoders、JevEmbed](encoders.md)。

## 版本与文件身份

[资产清单](results/assets.json)记录原始文件与配套分词器、配置文件等的 SHA-256。复现时保留原始相对目录并逐文件核对，尤其不能仅凭适配器通过形状校验就确认权重版本。下表仓库链接固定到来源提交。

| 目录 ID | 仓库与提交 | model.safetensors SHA-256 |
| --- | --- | --- |
| `bge-small-zh-v1.5` | [BAAI/bge-small-zh-v1.5 @ 7999e1d335](https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620) | `354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026` |
| `bge-small-en-v1.5` | [BAAI/bge-small-en-v1.5 @ 5c38ec7c40](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a) | `3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad` |
| `e5-small-v2` | [intfloat/e5-small-v2 @ ffb93f3bd4](https://huggingface.co/intfloat/e5-small-v2/tree/ffb93f3bd4047442299a41ebb6fa998a38507c52) | `45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1` |
| `gte-small` | [thenlper/gte-small @ 17e1f347d1](https://huggingface.co/thenlper/gte-small/tree/17e1f347d17fe144873b1201da91788898c639cd) | `9a1eb90bbac323ea08aa5629b624fe6ae75db121b904799c2266a1e2c2de22d2` |
| `minilm-l6-v2` | [sentence-transformers/all-MiniLM-L6-v2 @ 1110a243fd](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) | `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db` |
| `multilingual-e5-small` | [intfloat/multilingual-e5-small @ 614241f622](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3) | `1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477` |
| `paraphrase-multilingual-MiniLM-L12-v2` | [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 @ e8f8c21122](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42) | `eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b` |
| `all-mpnet-base-v2` | [sentence-transformers/all-mpnet-base-v2 @ e8c3b32edf](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/tree/e8c3b32edf5434bc2275fc9bab85f82640a19130) | `78c0197b6159d92658e319bc1d72e4c73a9a03dd03815e70e555c5ef05615658` |
| `granite-embedding-small-english-r2` | [ibm-granite/granite-embedding-small-english-r2 @ 2ab6fa8ea2](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2/tree/2ab6fa8ea2d674564defd37171ae19079b864b33) | `dcbfaf2ee50d358763cbc0c08e5b045ecbf6aeb02dc0e86ffb910029bf9ebb5f` |
| `nomic-embed-text-v1.5` | [nomic-ai/nomic-embed-text-v1.5 @ e9b6763023](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5/tree/e9b6763023c676ca8431644204f50c2b100d9aab) | `9e7d262b1fe5ea350782829496efa831901b77486bbde1cea54a4c822d010d5c` |
| `jevembed-kalm-mini` | [HIT-TMG/JevEmbed-KaLM-Embedding-V2.5 @ f23f17857e](https://huggingface.co/HIT-TMG/JevEmbed-KaLM-Embedding-V2.5/tree/f23f17857e6a55b164eab868ce21e8a57970371a) | `f2723301353e6fbba47c483f2fe8ddeec045b0f2dd53c149298736f9937b1ddc` |
| `jevembed-qwen3-0.6b` | [HIT-TMG/JevEmbed-Qwen3-Embedding-0.6B @ e4a71aacd9](https://huggingface.co/HIT-TMG/JevEmbed-Qwen3-Embedding-0.6B/tree/e4a71aacd9b47ae6106fe57b7bf1c39992dc7ab1) | `d3e90fdeb21415b57f474d5ac24b9c9f557c538d54e28b651f8ce637c42f4032` |

以下为同源的 Maomi GGUF 派生文件，沿用相应 C# 模型入口。目录 Web 入口仍使用上表的原始权重，文件名不作为新的 Web 模型 ID。MiniLM 的 F16 和 Q8_0 作用于二维学习矩阵，一维偏置和归一化权重仍为 F32。Q8_0 在投影前解码，不能按原生 INT8 矩阵乘法计。JevEmbed 的两个 F32 GGUF 包含分词器与 RoPE 表，摘要取自对应 `jevembed-f32.manifest.json` 的 `output`，独立验证范围见 [Encoders 与 JevEmbed 报告](encoders.md)。

| 来源 ID | GGUF 文件 | SHA-256 |
| --- | --- | --- |
| `minilm-l6-v2` | `minilm-l6-v2-f16.gguf` | `23a31aeead48266a291984c18d4131aed3f921faea97c70926c7721e2a034cf2` |
| `minilm-l6-v2` | `minilm-l6-v2-f32.gguf` | `a479633e1b70d61f6cecc720542e0e7aeaa4c7dae021c526a7be855223d6b62f` |
| `minilm-l6-v2` | `minilm-l6-v2-q8_0.gguf` | `aa31bceecfaa67751d132597a36c3e7b019f2d7e766490d00f0c960bf1343281` |
| `jevembed-kalm-mini` | `jevembed-f32.gguf` | `1b6e35a33b87f39e3748312456bf3674f01b0c19a6afa5221074d985fab729b9` |
| `jevembed-qwen3-0.6b` | `jevembed-f32.gguf` | `1948bb187efb3b4dd0b973966e90ff28220b311b7e9c1e1fcc11c2589f850308` |

## 已有知识库何时需要重建

1. **同模型、同权重、同输入规则，只升级推理实现**。先校验上述文件以及文档切分、前缀、分词、截断、维度、池化、归一化、距离度量和索引参数。保留旧文档向量，回放新查询，评估生产数据中得分相近的候选，通过[验收门槛](PLAN.md)后可保留原索引。升级期间继续写入时，另测旧查询访问新文档和混合索引，保留回滚版本。
2. [本次精确检索](results/retrieval.csv)对照旧查旧库、**新查旧库**、旧查新库、新查新库和新查交替混排的新旧文档。12 个原始文件及 MiniLM 的三种 GGUF 都覆盖双语帮助集。中文 BGE 加测 MLQA 中文库，英文 BGE 与 MiniLM 原始文件加测英文库，两款多语模型各测中、英文库。每个 MLQA 库有 1000 个段落、中文和英文查询各 100 条。各文件独立比较新旧实现，370 行 `group=all` 中未见首位变化，帮助集 Top-3、MLQA Top-10 与旧版的集合重合率均为 1。该结果只覆盖这些样本和[精确余弦排序](quality.py)，不保证任意近似索引的候选召回。
3. **更换权重、文档模板、分词、文档切分或向量定义**。使用新版本标识另建索引。只改查询模板时可先保留旧库，单独验证新查询对旧库的召回。切换存储精度也须另做迁移验收。MiniLM 的 [56 条同文本对照](results/numeric.csv)中，原始 F32 对 GGUF F32 的最大分量差为 0，F16 与 Q8_0 分别约为 0.000204 和 0.00576。各自同精度升级通过并不能证明跨精度混库安全。
