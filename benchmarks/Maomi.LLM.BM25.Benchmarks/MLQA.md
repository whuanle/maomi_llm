# BM25 只读快照的中英文问题回放

运行版本为 `0403409`，含三词及以上的稀疏评分分支。机器为 Windows x64、i5-13600KF、.NET 11 Release。八个专用客户端线程共用逻辑核 8 和 10。机器同时运行绑定到其他核心的任务，缓存、温度和带宽仍有干扰。

| MLQA V1 测试集 | 段落 / 分块 | 问题 | 来源段落在前五 | 实时 → 快照，查询/秒 | P95，毫秒 | CPU 毫秒/问 | 分配，字节/问 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [中文](mlqa-zh.jsonl) | 4,546 / 4,602 | 5,137 | 3,793 | 6,739 → 63,381 | 2.323 → 0.051 | 0.164 → 0.030 | 5,594 → 6,054 |
| [英文](mlqa-en.jsonl) | 9,916 / 15,234 | 11,590 | 9,138 | 1,001 → 22,010 | 14.201 → 0.156 | 1.025 → 0.084 | 13,719 → 14,337 |

每段独立写入一个默认配置的文档，使用全局序号作为 ID。两种搜索都取前五。先对每个问题用实时索引生成参考结果并检查快照，再交替执行三轮 AB、BA、AB。每轮两版用同一打乱的序列，每个问题各查一次。所有轮次的结果条数、顺序、文档和分块标识、来源、偏移、长度、文本与分数均相同。校验在计时之外。来源段落命中只衡量前五中是否包含问题所属段落，不代表问答准确率。

表内各指标独立取三轮中位数。吞吐计入放行线程到最后一个客户端结束，P95 是每轮单次同步 Search 耗时的最近秩分位。短轮的 CPU 计数粒度有限。输入文件的 SHA-256 和逐轮汇总见表中链接，未存储问题或答案。

## 刷新与内存

初次创建快照，中文用时 74.2 毫秒，英文用时 300.4 毫秒。实时索引与快照共存时，GC.GetTotalMemory(true) 相对仅有实时索引分别增加 18.1 和 43.5 MiB。该采样包含输入，在生成参考结果之前完成，无法衡量进程峰值或刷新时新旧快照重叠的开销。这里的请求均针对固定版本，未计入创建或刷新耗时。

适合可按批发布的知识库。数据写入后，通过 [CreateSearchSnapshot 和原子替换](../../docs/retrieval/bm25.md) 发布新版本。要求写后立即可见的调用仍应使用 index.Search。合成模板、混读写测试见[基准说明](README.md)。

## 复跑

将 `$test` 指向本地 MLQA_V1/test。每种语言独立启动一个进程。

~~~powershell
(Get-Process -Id $PID).ProcessorAffinity = 0x500
$env:DOTNET_PROCESSOR_COUNT = 2
$env:DOTNET_TieredCompilation = 0
$proj = 'Maomi.LLM.BM25.Benchmarks'
dotnet build "benchmarks/$proj" -c Release -o artifacts/mlqa
foreach ($lang in 'zh','en') {
    dotnet "artifacts/mlqa/$proj.dll" --mlqa "$test/test-context-$lang-question-$lang.json" 8 3
}
~~~
