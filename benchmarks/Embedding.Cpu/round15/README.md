# JevEmbed 第十五轮，INT8 按需打包和五行投影

两款模型在同机对照中都缩短了文档推理时间。只跑短问的 INT8 进程省下约 314 MiB 和 252 MiB 峰值工作集。代价是短问预热后第一条长文要现场打包，单会话首条耗时分别增加约 119 和 98 毫秒。对首条长文延迟敏感的服务，可在开放流量前用同一已加载模型跑一条不少于 128 词元的代表性文档。

## 四核实测

对比基线为 `ad549f6` 的 INT8 适配器。使用上一轮原始 DLL 在同一台机器重新计时，避免不同日期的主机负载影响比较。Windows x64，i5-13600KF，逻辑核 0、2、4、6，.NET 11 Release，分层编译关闭，四会话、四个 CPU 名额和八个在途请求。每个模型每组交替先跑旧版或新版，三轮各开新进程。输入为相同顺序的原始 Safetensors 对应文本。每次调用单条 `Run`，没有向量缓存。两个版本的启动参数、CPU 设置和驱动相同。

| 32 段，共 7,654 词元 | 旧版三轮，秒 | 新版三轮，秒 | 中位数变化 | 进程 CPU 时间变化 | 新版有效词元/秒 |
|---|---|---|---:|---:|---:|
| KaLM Mini | 6.2642、6.2338、6.6870 | 5.9956、5.8295、5.9046 | 6.2642 → 5.9046，−5.74% | −6.93% | 1,296.27 |
| Qwen3 0.6B | 9.5489、9.6501、10.3394 | 9.2201、9.1380、9.1946 | 9.6501 → 9.1946，−4.72% | −4.77% | 832.44 |

每轮用两个固定短问按第一、第二、第一顺序预热三次。因此新版的整批计时已经包含首次 INT8 权重打包。计时覆盖分词、推理与输出构造，排除模型加载、预热、写盘和向量索引构建。两款模型三轮均满足[四核 10 秒目标](../PLAN.md)。[逐轮记录](rounds.csv)、[配对差异](paired.csv)、[中位数](summary.csv)和[24 次进程记录](records.zip)可离线核对。

| 模型及场景 | 加载，毫秒 | 三次短问预热，毫秒 | 加载、预热与实测之和，秒 | 峰值工作集，MiB |
|---|---:|---:|---:|---:|
| KaLM，100 问 | 1,735 → 1,272 | 203 → 345 | 4.887 → 4.518 | 1,770.05 → 1,456.31 |
| Qwen3，100 问 | 1,906 → 1,523 | 326 → 433 | 5.898 → 5.580 | 2,029.06 → 1,777.29 |
| KaLM，32 段 | 1,737 → 1,293 | 204 → 349 | 8.229 → 7.544 | 1,863.46 → 1,848.24 |
| Qwen3，32 段 | 1,907 → 1,540 | 306 → 430 | 11.863 → 11.160 | 2,151.39 → 2,136.65 |

- 各列分别取三轮中位数，合计列先按轮求和。合计未包含进程启动、会话创建、文件输入解析和线程池准备。10 秒目标只针对 32 段实测窗口。
- 100 个短问共 1,270 词元。提交至完成的 P95 分别从 284.86 降至 276.55 毫秒、359.84 降至 353.67 毫秒。短问仍走原 FP32 路径，几毫秒的变化受主机噪声影响。
- 旧版在加载时就读过前馈层权重。新版推迟读取，因此首次短问预热更慢。仅短问时不创建 INT8 权重矩阵。运行时仍按最坏情况预留预算，每组配对的受控内存高水位相同。处理长文后，两款模型仍保留约 309 和 251 MiB 的共享打包权重，直到模型和所有租约释放。长文实测窗口内的托管分配量随之增加约 309 和 251 MiB，峰值工作集只下降约 15 MiB。不能把短问内存收益外推到已经处理过长文的服务。

## 第一次长文的代价

[单会话测试](first.py)保留四个 CPU 名额，先完成相同的三次短问预热，再连续调用四次相同的 262 词元文档。首条取三轮中位数，后续先取每轮后三次的中位数，再取三轮中位数。每次都与第十四轮的对应向量摘要比较。[原始记录](first.json)含两版共 48 条输出的计时与每组复核后的摘要。

| 模型 | 首条，毫秒 | 后续，毫秒 | 加载、预热与首条之和，毫秒 |
|---|---:|---:|---:|
| KaLM Mini | 232.96 → 352.43 | 218.69 → 200.82 | 2,190.22 → 2,008.73 |
| Qwen3 0.6B | 394.31 → 492.50 | 370.24 → 352.42 | 2,629.08 → 2,454.11 |

## 实现和验证

1. [模型常量](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/JevEmbedConstants.cs)只先创建槽位和锁。含 EOS 达到 128 词元时，会话在已有计算许可内按矩阵打包。首遍跳过其他会话正在准备的矩阵，第二遍等待或补齐缺失项，并定期检查取消。只发布完整数组。取消时保留已完成的部分，后续请求可以继续。短问合批仍按单条长度分组。
2. [INT8 内核](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/JevInt8Projection.cs)在量化权重时直接加上无符号偏移，用 AVX 转置八组四字节数据，避免逐个散写。门投影和上投影复用一次激活量化，等待门投影全部完成后再原地计算 SiLU。VNNI 每次处理五行、16 个输出列。与三行版相比，每次装入的权重可用于更多输入行，组内点积和组间累加顺序不变。六行候选在 Qwen3 下投影的初筛中表现不稳定。
3. [标量参考与边界测试](../../../tests/Maomi.LLM.JevEmbed.Tests/Int8ProjectionTests.cs)独立检查每个打包字节、比例、尾行、偏移修正、成对投影和缓冲区别名。[合批测试](../../../tests/Maomi.LLM.JevEmbed.Tests/BatchTests.cs)覆盖短问不打包、首次打包取消、并发恢复时取消其中一个会话、已完成矩阵复用及释放。Safetensors 与 GGUF 各通过 24 项 INT8 合批检查。
4. 24 个计时进程的 1,584 条输出均与[第十四轮 INT8](../round14/README.md)逐字节一致，计数含重复回放。两款模型还重跑了 39 道检索问题、4 篇 961 至 989 词元长文和 56 条双语帮助输入，问题与文档向量摘要均匹配。[补充验证](extra.json)也保留了 FP32 对照。对这组固定语料，使用相同的余弦排序可得到上一轮的检索结果。INT8 与 FP32 仍需独立索引。
5. [回归归档](regression.zip)包含 184 项 JevEmbed 检查、真实模型现有 Web 路径、包消费者和程序集摘要。定向 Release 构建零警告、零错误，.NET 11 本地包 DLL 与计时版本相同，.NET 8–11 消费者与上轮输出相同。Runtime 343 项、CoreOnly 205 项、Runtime.Embedding 8 项及 Embedding.Packed、Embedding.Cpu、Embedding.Web 均通过。未验证 Linux、NativeAOT、全解决方案、长期负载及 INT8 Web 性能。

### 单线程微基准

[探针](probe/Program.cs)固定逻辑核 4，使用 262 行合成输入。每版本 16 个进程交替先后，每个形状每进程预热一次测三次，取 48 次测量的中位数。[原始记录](micro.zip)逐次核对打包字节和投影结果的 SHA-256。这里的单投影包括激活量化，不包含前馈层成对复用和模型加载。

| 输入宽度 × 输出宽度 | 打包，毫秒 | 投影，毫秒 |
|---|---:|---:|
| 896 × 4864 | 2.0850 → 1.3927 | 5.6114 → 4.7294 |
| 4864 × 896 | 1.6092 → 1.0495 | 6.1181 → 4.8993 |
| 1024 × 3072 | 1.3299 → 0.8637 | 4.1745 → 3.4152 |
| 3072 × 1024 | 1.2259 → 0.7764 | 4.2304 → 3.5572 |

## 复现

使用 Python 3.11 及以上版本，在仓库根目录运行离线复算。只需要标准库和仓库里的前序归档。

```powershell
$r = "benchmarks/Embedding.Cpu/round15"
python -B -S "$r/verify.py"
```

重新测量需准备[上一轮的输入和依赖](../round14/README.md#回归和复现)。将两个版本的 JevEmbed .NET 11 Release DLL 分别放入空实验目录的 `base`、`new` 子目录，旧版来自 `ad549f6`。保持相同文件名，确认本机掩码与目标核对应。以下命令只向新目录写入结果。

```powershell
$env:EMBED_LAB = "G:/embed-lab"
$env:DOTNET_TieredCompilation = "0"
$work = "artifacts/r15-replay"
$out = "$work/report"
$dll = "Maomi.LLM.Runtime.Embedding.JevEmbed.dll"
dotnet build "$r/../round14/driver" -c Release
dotnet build "$r/probe" -c Release
python -B "$r/../round14/measure.py" --prepare --source "$work/inputs"
python -B "$r/compare.py" --run --base "$work/base/$dll" --new "$work/new/$dll" --work "$work/run" --source "$work/inputs" --models "$env:EMBED_LAB/models"
python -B "$r/compare.py" --collect --work "$work/run" --output $out
python -B "$r/first.py" --run --work "$work/run" --source "$work/inputs" --models "$env:EMBED_LAB/models" --output $out
python -B "$r/../round14/extra.py" --run --driver "$work/run/app/new/Driver.dll" --output $out

$app = "$work/probe"
Copy-Item "$r/probe/bin/Release/net11.0" $app -Recurse
$proc = Get-Process -Id $PID
$mask = $proc.ProcessorAffinity
try {
    $proc.ProcessorAffinity = 0x10
    foreach ($j in 0..15) {
        $order = @("base","new")
        if ($j % 2) { [array]::Reverse($order) }
        foreach ($v in $order) {
            Copy-Item "$work/$v/$dll" "$app/$dll"
            dotnet "$app/Maomi.LLM.JevEmbed.Tests.dll" > "$work/bench-$v-$j.csv"
        }
    }
} finally {
    $proc.ProcessorAffinity = $mask
}
python -B "$r/micro.py" --collect $work --output $out
```
