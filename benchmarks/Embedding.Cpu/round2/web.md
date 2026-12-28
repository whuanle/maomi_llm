# 第二轮嵌入服务调度

第一轮合并点为 `0cd05ad`。[队列及生命周期](../web.md)中的 HTTP 契约、受控字节与 CPU 额度、排队超时、代次隔离、客户取消和长句让行上限保持不变。下列开发测试验证功能，四核正式对比单独计时。

## 三个改动

1. [直接提交](../../../src/Maomi.LLM.Web/EmbeddingDispatcher.cs)。队列为空且尚有执行名额时，在锁内预留名额和输入字节，出锁后申请模型许可，向 Core 的专用计算线程提交。省去一次 `Task.Run` 和等待链表节点。同步执行的 JevEmbed 仍交给线程池，已入队任务仍异步派发。无额外凑批等待。
2. 多名额分批。设全局剩余等待数为 Q、执行名额为 W、配置条数上限为 B。首条已取得模型许可，不算在 Q 内。`MAOMI_EMBEDDING_BALANCE=1` 且 W > 1 时，条数上限为 `min(B, max(2, ceil((Q+1)/W)))`。例如 W=4、Q=4、B=8 时最多取 2 条。队列持续增长时允许更大的批次。关掉该选项或 W=1 时仍按 B 收集，B=1 时不合批。Q 包含其他模型的等待任务，实际入批仍须满足同一模型、同一代次和长度限制。它不保证批次等长，也不能抢占已经开始计算的文档。
3. [有界会话复用](../../../src/Maomi.LLM.Web/EmbeddingHost.cs)。所有非 JevEmbed 模型共用一个空闲池。每批仅租用一个匹配模型实例 ID 和泛型输入输出类型的会话。若没有匹配且池非空，先释放一个旧会话再创建新会话。Core 在任务完成前释放输入和写入许可，归还时不保留 KV、用户文本或向量。卸载会先排空该模型的许可，再移除空闲引用，由原运行时释放租约。单条与批量交替、跨模型交替仍可能引起替换。JevEmbed 两个独立同步会话池维持原状。总会话预算仍为 `3 × W`。

## 功能复核

Windows x64，.NET 11 Release，开发进程仅运行在逻辑 CPU 8、9。独立输出目录，无常规 bin 构建。仓库根目录执行以下命令。

```powershell
(Get-Process -Id $PID).ProcessorAffinity = 0x300
$env:DOTNET_PROCESSOR_COUNT = '2'
$out = 'G:/embed-r2/webdev'
dotnet build tests/Maomi.LLM.Embedding.Web.Tests -c Release --artifacts-path $out -m:1 -p:NuGetAudit=false -p:UseSharedCompilation=false
dotnet "$out/bin/Maomi.LLM.Embedding.Web.Tests/release/Maomi.LLM.Embedding.Web.Tests.dll" G:/embed-lab/models bge-small-zh-v1.5 minilm-l6-v2 all-mpnet-base-v2
```

- [调度回归](../../../tests/Maomi.LLM.Embedding.Web.Tests/Program.cs)通过。固定 2 个执行名额和 8 条不同请求，先让 2 条等待模型许可，再放行 1 条。其余 6 条仍在队列中，开启分摊后首批 4 条，关闭后首批 7 条。两次均完整返回 8 条对应结果。单名额的 8+1、重复输入、取消、排队超时、故障重试、三批让行和注意力上限回归仍通过。
- 中文 BGE、MiniLM-L6-v2、MPNet 的默认与快速路径均通过。两个执行名额上交替运行中文 BGE 与 MiniLM 的单条和批量请求，三轮共 18 个任务，每个向量与独立单条结果最大分量差不超过 0.0001。卸载后受控字节归零。
- [Kestrel 回环](../../../tests/web_embedding_queue.py)使用临时数据目录、随机本地端口、独立密钥，服务亲和性 8、9，客户端发请求时亲和性 14。服务限制 1 个计算名额、1 个执行名额、2 个等待名额。共提交 8 批 9 条，主动触发 1 次拒绝，排队超时 0。跨模型、截断、停用、重启与重新编码均通过，受控峰值 341,039,526 字节，卸载后为零。

## 对照方法

对照旧版与新版整机开销时固定权重、CPU 亲和性、线程数、输入顺序、分词配置及客户端负载。新版内单独比较 `BALANCE=0/1` 时，直接提交和会话池均开启。单名额不能体现分批策略的差异。按成功请求的客户端总耗时计算 P95，按批号去重统计批大小，同时列出有效吞吐、拒绝数、超时数和峰值工作集。首批条数减少本身不能证明尾延迟改善。
