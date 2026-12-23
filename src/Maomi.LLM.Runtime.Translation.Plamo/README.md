# Maomi.LLM.Runtime.Translation.Plamo

可直接调用 `PlamoTranslationRuntime.Load("models/plamo-3-translate-0.8b/model.safetensors")`。同目录保留固定版本的 `config.json` 和 `tokenizer.jsonl`。运行时直接映射 163 个 BF16 张量，从词表计算分词代价，在内存中生成全局与局部位置表。

## GGUF 单文件加载

使用[导出工具](../../tools/model-export/export_hunyuan_gguf.py)将固定的 BF16 目录转换为 `maomiplamo` 布局。

```powershell
python tools/model-export/export_hunyuan_gguf.py $bf16Directory $outputDirectory --formats Q8_0 Q4_K Q4_K_M
```

将生成的 GGUF 文件路径传给原有 `ModelLoader.Load`，单条和批量会话接口相同。配置、源清单和 11 个辅助张量都在文件内。若需要验证全部矩阵字节，请为 `ExpectedModelSha256` 提供可信的 GGUF 文件摘要。

66 个矩阵直接映射。混合布局对嵌入、输出头、融合 QKV 和前馈下投影使用 Q6_K，其余使用 Q4_K。GGUF 投影使用连续 F32 累加。此布局仅适用于上述导出工具，详见译文对照（本地资料）、Q4_K 测速（本地资料）、Q8_0 与 Q6_K 复测（本地资料）和长提示分块与前馈并行测试（本地资料）。

## 批量解码

`model.CountPlamoInputTokens(new("Save changes?", "en", "zh-hans"))` 按实际分词器计算完整 PFML 提示长度，并应用 512 个词元的输入上限。AVX2/FMA 路径按已加载模型保存最多两个模板，每个最多 32 个词元。仅当单独编码的模板与完整提示的开头逐个 ID 一致时，才把未旋转的 K 和原始 V 复制到本次请求的缓存。模板前缀以源文本起点为界，首次构建期间的其他请求执行完整预填充。

两至三条输入已经就绪时，可在一个推理任务内共享 BF16 或 GGUF 投影。每条输入单独预填充、缓存未旋转的 K，解码时按自己的位置执行旋转和注意力。结果按提交顺序一起交付。每批使用一个工作区和 33 MiB 操作状态预算，输入与 KV 另计。取消或失败时整批回滚。

```csharp
await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1 });
await using var batch = runtime.CreatePlamoTranslationBatchSession(model);
var task = batch.Submit([new("The train arrives at noon."), new("Hello, world!")]);
var result = await task.Completion;
if (result.Output is null) throw new InvalidOperationException(result.Error?.Message);
foreach (var translation in result.Output) Console.WriteLine(translation.Text);
```

开启 `Streaming` 后需及时消费 `task.Events`。非终态事件的 `Delta` 是按输入顺序排列的逗号分隔词元 ID，`-1` 表示本步未输出。需要独立取消或各自交付时请使用单条会话。

## 单条会话

`PlamoTranslationSessionOptions.RetainedKvBlocks` 默认 0。设为正数后，会话重置时最多复用指定数量的已有 self KV 块。Core 清零全部保留数据，保留的块继续占用内存预算。每个完整块包含 16 个词元，占用 256 KiB，另计元数据。

宿主将 `EngineOptions.MaxCpuConcurrency` 从默认值 1 调到 4 后，支持 AVX2/FMA 的 CPU 可利用空闲许可并行执行大型 BF16 或 GGUF 投影及至少 16 行的因果注意力。注意力按查询行分工，共享只读 K/V 前缀。`PlamoTranslationSessionOptions.MaxProjectionThreads` 默认 4，包含调用线程，设为 1 可关闭请求内并行。BF16 投影仍按 256 个元素分段累加。

纯 C# CPU 的 PLaMo 3 Translate 0.8B causal translation runtime。仅加载固定 revision `81cf269eda669a128657aae7337fe6518eda772a` 的 Maomi BF16 导出及其专用 GGUF 转换，使用修正后的 contextual-decoder config。生产执行无 Python 或网络依赖。

注册 `PlamoTranslationRuntime.Adapter` 后通过 `ModelLoader` 加载。生产异步入口是 `LoadedModel.CreateInferenceRuntime` + `InferenceRuntime.CreatePlamoTranslationSession`，调用 `Submit` 后 await `Completion`，可选读取有界 `Events`。同步兼容入口是 `LoadedModel.CreatePlamoTranslationSession(...).Run(...)`。公共 `PlamoTranslationProgram` 支持手动 Core 组合。

完整可编译、已实际执行的公共 API 程序和命令见仓库 中文迁移文档（本地资料） 与 delivery/examples（本地资料）。它实际验证异步 Hello、同步 max1、手动 Core 的完整 FLORES0001、owner 关闭后的既有 lease、结果跨全部销毁和最终资源归零。包内相对链接以源码仓库根为基准。

请求默认 `en`→`zh-hans`，显式 null source 省略 source-language 字段。53个公布语言代码加一个 Easy Japanese 选项（`ja-easy`/`ja(easy)`）；每次请求独立，无对话历史。原始 source 最多65536 UTF-8 bytes，完整 PFML prompt最多512 IDs；identity-normalization262144-byte bound 是 raw cap 后不可达的防御界限。保留空白，拒绝非法 Unicode、Python blank 与 reserved `<|plamo:`，U+EE00 先作硬边界再丢弃。默认 decoder 先跳过1/0/3/16；legacy EOS2可见且分隔 UTF-8 groups，默认 ASCII space join，不 Trim/cleanup。

`MaxNewTokens` 为1..160（含EOS）；greedy one beam、无 sampling、penalty1.0、相等 logits 取最低ID；自然停止1/16，最后允许位置强制canonical1，并标记 ForcedEos/ReachedTokenLimit，即使max1或raw已EOS。TokenIds/AllTokenIds包含整个PFML+generated，GeneratedTokenIds排除整个prompt；SourceTokenCount≠InputTokenCount，CacheCount=input+generated−1，最后采样ID不forward。Text和两个私有immutable token views拥有自身数据，没有ICollection.SyncRoot backing-array出口，结果与enumerator跨模型/session/runtime销毁有效。

Core拥有IDs、lease、writer、CPU admission、事务与token-major Float32 selfKV。家族异步session在Busy/重置前ExpectedRevision检查后自动reset；admission失败或request失败可能已改变sequence/revision，重试读取当前Snapshot。手动Core必须使用同一model/adapter、empty idle sequence及16layers/1KVhead/width128/Float32、capacity≥512+MaxNewTokens−1；当前Core无程序可读layout查询，完整几何是调用者前置条件，优先工厂。不要持有worker/writer/CPU permit嵌套阻塞；同步Run/Dispose有scheduler guard。同步关闭在默认scheduler发起，清除并恢复其内部SynchronizationContext，保留ExecutionContext与Core own-operation guard。owner close拒绝新lease，既有lease继续。

完整prefill是非抢占合作fragment，有界循环检查取消；每次完整decoder input forward yield十进制sampled ID（含EOS），独立Publish统一decode文本。Core先Dispose operation，再原子决定cancel/commit；失败/超时/取消rollback。流是有界token IDs，不是增量译文；慢消费会产生backpressure。

BF16 路径中，163个BF16 neural tensors/890344960参数保持mapped，11个auxiliary张量验证后建立owned constants；无全量F32权重副本。每个admitted task声明33,091,584-byte scratch（排队/yield间也计入）与32MiB operation state；scratch仅fragment内借用，physical rent lazy，池可保留到runtime关闭。constants 258 MiB（含模板 2 MiB）、validation2MiB，最大selfKV raw K+V10,993,664bytes另加Core元数据；这些不是RSS承诺。Core保存normalized unrotated K/raw V，仅当前层gather转RoPE临时scratch，无duplicate cache/encoder/cross。注意力结束后，前馈层复用该层的临时空间。AVX2/FMA 路径直接读取 BF16，每 256 个元素做一次 F32 归约，按原顺序用双精度累加各段。见性能与验证（本地资料）。

Task1–4 SPEC/QUALITY已通过：原60+max1完整输出、default/scalar all133（gate.003）、真实512/160/671且5120全层KV slices、18组runtime、公有JIT和Windows x64 portable scalar AOT、tokenizer/config/ownership均有阶段证据。AOT只覆盖公共消费者，不声称全部60。BLEU48.0873965183897/chrF42.73497185180331/boundary8/8仅对既定小样本；共享负载Hello benchmark不证明稳定速度或全部53语言质量。Task5文档交付仍由独立评审决定；后续Index家族必做。

不支持任意raw checkpoint、其他PLaMo variants、HY/NLLB、历史/context/glossary/form/image API、sampling/beam或完整262k context。共享solution/CI/suite/pack/version/CLI/registry/docs/checklists统一交接，见 CENTRAL-HANDOFF（本地资料）。不建立空umbrella Translation contracts。
