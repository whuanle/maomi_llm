# 第三轮长短请求混合调度

## 复现和回退

目标是减少后台导入占满执行名额时短查询的等待。保留[第二轮的直接提交、动态分批与会话池](../round2/web.md)。启动 Web 之前在同一进程环境中配置，先用 4、2、1 三种长文阈值交替测量。

```powershell
$env:MAOMI_EMBEDDING_CPU = '4'
$env:MAOMI_EMBEDDING_WORKERS = '4'
$env:MAOMI_EMBEDDING_LONG_WORKERS = '2'
```

阈值范围为 1 至 `WORKERS`。删除 `MAOMI_EMBEDDING_LONG_WORKERS` 或设为 `WORKERS` 后重启即可恢复原调度。单执行名额时始终使用原规则。该实验选项只影响出队顺序，批大小、线程上限、是否允许重排权重仍由原有选项控制。

## 调度边界

1. [调度器](../../../src/Maomi.LLM.Web/EmbeddingDispatcher.cs)沿用短句判定。支持合批的 BERT 和 MiniLM 使用保守词元估算，其他包使用 UTF-16 长度提示，超过 128 视为长文。调度长度与真实分词可能不同。长问题可能被归为长文，短段落也可能被归为短句。客户端不能通过声明优先级跳队。
2. 直接提交与排队提交都在同一把锁内记录已占用名额的长文数。计算完成、取消、失败、预算拒绝和等待模型许可超时均在 `finally` 归还名额。已经开始的长文不会被抢占。没有短句排队时，纯文档可以立即用满全部名额，没有空转的保留线程。
3. 队首长文原本允许三个短批先行。长文在途达到阈值时，短批最多先行十二次，每次只挑最早的等待短句做批首。该长文从提交到现在的等待超过 `min(QUEUE_MS / 4, 200 ms)` 或在途长文数低于阈值时，恢复原三批规则，不重置之前的让行次数。如果已让行至少三批，下次派发就会选队首长文。此时间条件在名额可用时检查，不能保证任何请求在 200 毫秒内返回。
4. 长文阈值是混合负载的调度提示。严格限制仍包括总执行名额、计算线程、等待条数、等待期限、受控内存、同实例合批、每条和每批词元上界及注意力平方和。不能依靠该选项隔离不同租户或保证独立 CPU 配额。已有长文同时执行期间新到的短句仍需等待。

## 功能回归

Windows x64、.NET 11 Release，开发进程仅用逻辑处理器 8 和 9，独立构建输出。以下命令在仓库根执行，测试服务自行选择随机本地端口。

```powershell
(Get-Process -Id $PID).ProcessorAffinity = 0x300
$env:DOTNET_PROCESSOR_COUNT = '2'
$out = 'G:/embed-r3/webdev'
dotnet build tests/Maomi.LLM.Embedding.Web.Tests -c Release --artifacts-path $out -m:1 -p:NuGetAudit=false -p:UseSharedCompilation=false
dotnet "$out/bin/Maomi.LLM.Embedding.Web.Tests/release/Maomi.LLM.Embedding.Web.Tests.dll" G:/embed-lab/models bge-small-zh-v1.5 minilm-l6-v2 all-mpnet-base-v2
$env:TEMP = $out
$env:TMP = $out
python tests/web_embedding_queue.py "$out/bin/Maomi.LLM.Web/release/Maomi.LLM.Web.dll" G:/embed-lab/models
```

[调度测试](../../../tests/Maomi.LLM.Embedding.Web.Tests/Program.cs)先占用两个执行名额，再排入长文 L 和 13 条短句 a 到 m。关掉合批，释放第二个名额，保留第一个请求在途。前三组用两条长文占满两个名额，第四组只保留一条短句在途并取消唯一正在执行的长文。

| 长文阈值 | 条件 | 实际后续顺序 |
|---:|---|---|
| 2 | 原调度 | `abcLdefghijklm` |
| 1 | 已有一条长文执行 | `abcdefghijklLm` |
| 1 | 队首长文已等 250 ms | `abcLdefghijklm` |
| 1 | 取消唯一在途长文 | `abcLdefghijklm` |

四组均释放全部许可和受控字节。原有队满、故障后重试、取消、代次隔离和合批测试通过。中文 BGE、MiniLM-L6-v2、MPNet 默认及快速路径通过，双名额交替 BGE 和 MiniLM 单条与批量回归通过。[Kestrel 回环](../../../tests/web_embedding_queue.py)在单执行名额下提交 8 批 9 条，主动触发一次拒绝，排队超时 0，卸载后受控字节为零。

四核性能须在相同请求顺序和并发度下分别计算短问 P95、长文 P95、两类等待时间、成功向量吞吐和拒绝率。上表只验证调度顺序。让行更多可能降低文档吞吐，实际收益以混跑记录为准。
