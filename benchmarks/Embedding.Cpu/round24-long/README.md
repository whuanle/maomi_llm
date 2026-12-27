# 第 24 轮四路长段落复测

在 Windows 四核下，长输入保留请求内调度器后，GTE small 六轮的吞吐和 P95 都改善，MiniLM L6 五轮吞吐改善，P95 中位数相差 0.06 ms。下表为同机配对的第 23 轮 → 本次长输入改动，逐列取六轮中位数。

| 模型 | 吞吐，条/s | P95，ms | 最后三次完成耗时，ms | CPU，ms/条 | 峰值工作集，MiB |
|---|---:|---:|---:|---:|---:|
| GTE small | 41.42 → 45.13 | 200.67 → 183.28 | 182.08 → 84.29 | 83.74 → 84.72 | 214.35 → 214.31 |
| MiniLM L6 | 110.58 → 117.68 | 50.46 → 50.40 | 39.03 → 20.05 | 32.71 → 32.47 | 157.97 → 157.88 |

- GTE 吞吐提高 8.95%，P95 降低 8.66%，每条 CPU 时间增加 0.98 ms。MiniLM 吞吐提高 6.42%，P95 四轮降低、两轮升高，最慢的一对增加 6.61 ms。MiniLM 的 P95 基本持平。
- 第 29 条请求完成时，32 条中只剩三条。表中最后三次完成耗时取第 32 次和第 29 次完成时间之差（`drain_ms`）。两款模型合计 12 对的这一时段都缩短。完整回放还包含前 29 次完成所需的时间。持续有新请求到达时，CPU 许可可能一直被占用，需单独测量稳态吞吐。
- 一轮 32 条的累计托管分配中位数分别增加约 34 KiB 和 24 KiB。所有数据见[逐轮记录](rounds.csv)与[中位数](medians.csv)。

## 调度与对照

[第 23 轮](../round23/README.md)会在请求开始时判断空闲许可。四个会话各自持有一个许可时，新请求直接串行完成。其他请求提前结束后，这个长请求仍由单线程完成剩余层。

本次对 BERT 和 MiniLM 的单条输入，在 packed、FP32 FMA、请求线程上限为 2～4 且分词后至少 128 个词元时保留调度器。首次尝试派发时，若活跃许可超过一半，由请求线程继续计算，后续算子再检查。观察到至少半数许可空闲后，恢复常规派发。每次辅助计算都要通过共享调度器的 `TryExecuteSpare`，排队中的请求优先。[调度逻辑](../../../src/Maomi.LLM.Runtime.Embedding.Shared/BertHelpers.cs) · [CPU 许可](../../../src/Maomi.LLM.Runtime/Execution/CpuScheduler.cs)

逐轮记录中的三组比较分别使用同期基线，主机负载有波动。

| 比较 | GTE 吞吐，条/s | GTE P95，ms | MiniLM 吞吐，条/s | MiniLM P95，ms |
|---|---:|---:|---:|---:|
| retest，第 22 → 23 轮 | 36.07 → 36.39 | 228.82 → 223.95 | 100.25 → 83.68 | 60.24 → 78.41 |
| immediate，第 23 轮 → 有空闲即尝试派发 | 41.65 → 45.23 | 201.40 → 182.78 | 110.13 → 117.96 | 49.87 → 50.70 |
| update，第 23 轮 → 首次派发检查半数许可 | 41.42 → 45.13 | 200.67 → 183.28 | 110.58 → 117.68 | 50.46 → 50.40 |

复测旧二进制时，GTE 有四轮吞吐下降，合并中位数仍提高 0.90%，历史下降 7.4% 的幅度未稳定复现。MiniLM 六轮 P95 都升高，差值从 0.03 到 63.49 ms，同一版本在各时段的绝对值差距较大。立即派发的试验里，MiniLM 五轮 P95 升高，因此保留首次派发检查。试验版相当于长输入创建 `BertHelpers` 时将 `_deferUntilSpare` 留空。

## 复测方法

2026 年 12 月 27 日，Windows x64、i5-13600KF，逻辑核 0、2、4、6，.NET 11 Release JIT，关闭分层编译和 ReadyToRun。独占同一计时锁，四个会话共享权重与四个 CPU 许可。每进程预热后回放 32 个 MLQA 段落，其中 21 条达到 128 词元，GTE 截断 1 条，MiniLM 截断 10 条。吞吐按整轮墙钟，P95 取单条执行耗时从小到大的第 31 项。前三轮按种子 1226、1227、1228 洗牌，后三轮复用对应输入，反转新旧进程的次序。

三组共 36 对、1,152 次向量比对，含重复回放。输入、词元数、截断标记、维度与输出字节逐对一致。另用 6 款模型复核 210 个边界输入和拒绝截断行为。Packed.Tests 通过 26,936 个投影位置及 5 款 Safetensors、3 种 MiniLM GGUF 的直接调用、批处理和取消检查。

按[基准说明](../README.md)准备模型与语料。第 22、23 轮分别使用 `1671465`、`a38efea` 对应的向量构建。复现 update 时，从本次长段落提交的仓库根目录用 PowerShell 7 执行以下命令，使用全新的输出目录。

~~~powershell
$env:EMBED_LAB = "G:/embed-lab"
$lab = "G:/community-cpu-1227"
$work = "$lab/reproduce24-long"
git worktree add --detach "$work/old" a38efea
(Get-Process -Id $PID).ProcessorAffinity = 0x3000
$flags = @("-c","Release","-f","net11.0","-m:2","-p:UseSharedCompilation=false","-p:Candidate=true","-p:IsPackable=false","-p:NuGetAudit=false")
dotnet build "$work/old/benchmarks/Embedding.Cpu" @flags -o "$work/base"
dotnet build benchmarks/Embedding.Cpu @flags -o "$work/new"
$pair = @("--base","$work/base","--new","$work/new")
$measure = "benchmarks/Embedding.Cpu/round21/measure.py"
$opts = @("--lock","$lab/formal.lock","--workloads","doc4","--indices","5","1")
python -B $measure @pair @opts --output "$work/current"
python -B $measure @pair @opts --output "$work/reverse" --reverse
python -B benchmarks/Embedding.Cpu/round22/edges.py @pair --output "$work/edges" --mask 3000
~~~
