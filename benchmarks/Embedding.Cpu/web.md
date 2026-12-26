# 文本嵌入 Web 调度与生命周期

`POST /v1/embeddings` 的输入仍然是单条原文，没有服务端检索前缀、查询缓存或最终向量缓存。旧版每个槽位持有一个同步会话，执行中再来的请求直接得到 429。新版在 [ModelService](../../src/Maomi.LLM.Web/ModelService.cs) 的模型槽位和原生推理之间增加[有界队列](../../src/Maomi.LLM.Web/EmbeddingDispatcher.cs)，配置与响应头见 [Web 说明](../../src/Maomi.LLM.Web/README.md)。单进程的 12 个嵌入模型使用同一份计算和内存额度。决策、翻译、OCR 与视觉维持原有调度，各任务额度单独核算。

## 准入、成批和取消

1. 先校验模型和文本，再为等待载荷预留 `1024 + 2 × input.Length` 字节。预留量含输入与队列元数据估算。ASP.NET Core 在此之前完成请求体反序列化，HTTP、JSON、GC、线程栈和系统文件页驻留需另外观察。受控预算耗尽或队列满返回 429，等待超时返回 504，客户端断开时撤销节点。
2. 全局最多执行 `WORKERS` 批，每批取得对应加载代次的槽位许可。首条选出后，扫描同代、同槽、同模型、同为原文配置的已排队短句。没有主动延时，合批等待窗口为零。插队上限为每个长句队首三批短句，避免连续短句让队首长文档一直等。已经执行的长文档不能抢占。
3. BERT 四模型和 MiniLM 按 WordPiece 保守上界筛选同伴。含起止标记 2 个，ASCII 空格、制表、换行不计，其他 ASCII 和常见汉字按 1 个计，其余 UTF-16 单元按 4 个预留。每条上界最多 128，整批上界不超过 512 或 256，平方和不超过 32,768。[JevEmbed 短问合批](round10/README.md)默认关闭。设 `MAOMI_EMBEDDING_JEVEMBED_BATCH=1` 后，用原始 UTF-8 字节数加 1 估算开销，含空白，每条至多 128、整批至多 512，沿用平方和限制。实际分词仍在模型包内进行，拼接有效行，逐句独立注意力、位置和池化，不填充。其他模型按 UTF-16 长度区分长短，单条执行，实际长度受模型上限约束。
4. [EmbeddingHost](../../src/Maomi.LLM.Web/EmbeddingHost.cs) 每个模型只加载一份权重，首批创建可重试的专属运行时。每个在途批次使用独立推理会话并独占临时工作区。JevEmbed 为同步会话，按需建立至多 `WORKERS` 个，归还后复用。每个模型首次使用后可保留工作区。停用时堵住新请求、取消本代等待和在途计算，排空许可后释放运行时、会话和权重。
5. 断开一个客户端只取消相应答复，整批客户端离开时才终止计算。模型卸载可以终止整个批次。推理失败时整批失败，服务不自动重试。计算成功后按输入顺序映射独立结果，返回给每条请求。保留原有 `float[]` 响应类型及复制，不把可变工作区借给序列化器。

`X-Maomi-Queue-Ms` 从申请调度到取得槽位并收集批次，包含线程池投递。等待以外的耗时须按每条客户端完整耗时扣除该条排队时间后再聚合。`submittedVectors` 与 `batches` 在提交计算时累计，包含之后取消或失败的工作。有效吞吐只计算客户端收到并验证的完整向量。一次批号对应一次提交，不能把同批每行的 `X-Maomi-Batch-Tokens` 累加。

## 独立回归

Windows x64、i5-13600KF、Release JIT、.NET 11，限制在逻辑 CPU 12。以下是功能测试，四核并发容量另按 HTTP 客户端记录计算。请在仓库根执行，模型目录由 [prepare.py](prepare.py) 准备。

```powershell
$lab = 'G:/embed-lab'
$ids = (Get-Content -Raw src/Maomi.LLM.Models/catalog.json | ConvertFrom-Json | Where-Object group -eq 'Embedding').id
dotnet build tests/Maomi.LLM.Embedding.Web.Tests -c Release
dotnet tests/Maomi.LLM.Embedding.Web.Tests/bin/Release/net11.0/Maomi.LLM.Embedding.Web.Tests.dll "$lab/models" @ids
python tests/web_embedding_queue.py src/Maomi.LLM.Web/bin/Release/net11.0/Maomi.LLM.Web.dll "$lab/models"
```

- [调度测试](../../tests/Maomi.LLM.Embedding.Web.Tests/Program.cs) 包括超时、队满、预算异常、断连、整批取消、单行取消、重复文本、分代、注意力上界、队首公平、异常后重试和释放。12 个适配器均以默认和快速配置加载真实权重。五个支持合批的模型每组测试 8 + 1 条，其余七个模型各用一条短句。所有结果与同配置独立调用逐分量比较，绝对差不超过 0.0001，各组卸载后受控字节归零。[输出](results/web-dispatch.txt)
- [本地 Kestrel 测试](../../tests/web_embedding_queue.py) 同时启用中文 BGE 与 MiniLM，队列容量 2。验证未授权、非法输入、跨模型队满、截断至 512、两条短句同批且输出对应、停用时取消与重新启用。峰值计算线程 1，受控峰值 341,039,526 字节，主动触发 1 次拒绝，未发生等待超时，两模型停用后受控字节归零。[输出](results/web-lifecycle.txt)
- 首次测试发现全角问号被估算为整句上限，中文短句无法合批。改为按字符保守估算。另一次客户端取消与 `WaitAsync(client)` 抢先完成，导致等待节点未及时释放。改为由队列回调完成请求，断连后立即重试的测试已通过。
