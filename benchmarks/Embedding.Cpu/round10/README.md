# JevEmbed 第十轮，短问合批

从[第九轮](../round9/README.md)选定版本 `a46c5b5` 出发。KaLM Mini 与 Qwen3 0.6B 支持 [RunBatch](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/JevEmbedSession.cs)，一次接收 1–8 条原文，按输入顺序返回独立结果。建议已经拿到多个短问时先试每批 4 条。需要单独取消、尽早拿到某一项或并发处理长文时，继续用独立会话的 `Run`。

```csharp
using var session = model.CreateJevEmbedSession();
var results = session.RunBatch(["退款多久到账", "怎么改地址", "快递到哪了", "如何申请换货"], ct);
```

## 执行方式

- 每次调用占用一个会话和一份工作区。逐条编码并保留 EOS，单条照常截断或按 `RejectTruncation` 拒绝。超过 1,024 个有效词元就分组。FP32 分块投影从 128 行开始，为保留单条规约顺序，短文组严格小于 128 行，长文只与长文合并。
- [投影按组执行](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/JevEmbedModel.cs)，每条单独拆头、计算位置、注意力和池化，无填充。KaLM 用各自的平均值。Qwen3 末层先投影全部 K/V，再按顺序提取各文档末行，仅为每篇计算一个查询。所有分段完成注意力后才能复用同一块临时内存合头。
- 同一批共用取消令牌。出错或取消时没有部分返回。整批完成后各条向量均已复制，后续推理可以复用工作区。单条接口和默认精度保持原状。

## 固定输入的进程内对照

Windows x64，i5-13600KF，逻辑核 0、2、4、6，.NET 11 Release，关闭分层编译，开启 AVX2/FMA 和 FP32 累加。对照双方来自同一份程序集。每进程加载一款原始 Safetensors，创建 4 个会话，逐条预热两句，再按本组批量额外预热一次。计时从正式分发开始，含分词、推理、池化和结果复制，排除加载、预热和文件读写。计时后仅抽取共享阈值常量并整理调度回调，最终构建另做 Web 和回归验证。

[驱动](driver/Program.cs)维持最多 8 条在途请求。批大小为 1 时调用 `Run`，其余调用 `RunBatch`。同时工作批数为 `min(4, 8 / 批大小)`，每批同时提交结果并补足窗口。100 条按 8 条分组时最后一批只有 4 条。先筛选 48 问和 12 段，再正式测量 100 问共 1,270 词元和 32 段共 7,654 词元。每轮轮换运行顺序，同一模型同一轮共享输入顺序。P95 从模拟提交至整批完成取最近秩，表中各指标取三轮中位数。主机有其他负载，按本轮同期基线解读。

| 模型 | 每批条数 | 100 问秒数 | 问/秒 | P95 毫秒 | CPU 秒 | 工作集峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|
| KaLM | 1 | 2.9618 | 33.76 | 295.37 | 11.56 | 1456.35 |
| KaLM | 2 | 2.3097 | 43.30 | 245.26 | 8.92 | 1459.09 |
| KaLM | **4** | **2.1988** | **45.48** | **219.34** | 8.13 | 1458.64 |
| KaLM | 8 | 2.3584 | 42.40 | 263.18 | 8.20 | 1458.12 |
| Qwen3 | 1 | 3.6003 | 27.78 | 350.13 | 14.16 | 1777.26 |
| Qwen3 | 2 | 2.7506 | 36.36 | 297.86 | 10.88 | 1781.75 |
| Qwen3 | **4** | **2.7088** | **36.92** | **278.21** | 9.92 | 1780.63 |
| Qwen3 | 8 | 2.8689 | 34.86 | 281.59 | 9.81 | 1780.12 |

4 条合批时，两款模型每 100 问的托管分配中位数分别增加 2,904 和 2,856 字节。四会话受控峰值分别为 2,452,587,260 和 2,922,596,092 字节，与[上一轮](../round9/rounds.csv)相同。8 条批次只能有一个在途工作批，KaLM 第三轮 P95 达到 344.88 毫秒。

## 长文对照

| 模型 | 单条 32 段 | 每批 2 段 | 总耗时变化 | 单条 P95 | 合批 P95 |
|---|---:|---:|---:|---:|---:|
| KaLM | 11.0548 秒 | 11.5566 秒 | +4.54% | 3.925 秒 | 6.891 秒 |
| Qwen3 | 13.4077 秒 | 14.0191 秒 | +4.56% | 4.718 秒 | 7.577 秒 |

两款模型三轮均由单条执行胜出，仍未达到 10 秒目标。每批的输出须等同伴一起完成，长短不一时会拉高单条尾延迟。建库时间仅覆盖生成向量，不含建索引和落盘。详见[汇总](summary.csv)、[逐次测量](rounds.csv)和[时序及向量摘要](records.zip)。

## Web 短问

[服务端](../../../src/Maomi.LLM.Web/README.md)默认关闭 JevEmbed 合批。保持每个 HTTP 请求一条原文，只合并同模型同代次已排队的短问，不增加等待窗口。按原始 UTF-8 字节数加 1 估算，每条至多 128，整批至多 512，平方和至多 32,768。超出单条界限时独立执行。最终分词和分组由会话处理。

本地回环压测按关、开、开、关的顺序启动四个独立进程。每进程对每款模型先并发预热 8 问，再以 8 个并发客户端发送 100 问。两次配对使用不同顺序。两组均为四个 CPU 名额、两个执行名额，批量上限 4，FP32 已开启。计时包括 HTTP 建连、排队、服务端推理、序列化与客户端读取响应体，不含客户端 JSON 解析。各指标为两轮的中位数。

| 模型 | 每秒问数，关 → 开 | 吞吐变化 | P95 毫秒，关 → 开 | P95 变化 | 排队 P95 毫秒，关 → 开 |
|---|---:|---:|---:|---:|---:|
| KaLM | 31.16 → 40.66 | +30.48% | 288.50 → 282.74 | −2.00% | 212.76 → 97.46 |
| Qwen3 | 25.43 → 33.54 | +31.91% | 355.56 → 318.09 | −10.54% | 265.13 → 127.12 |

开启时每批平均约 2.25 和 2.30 条。实际到达次序决定合批情况。KaLM 的端到端 P95 改善较小，主要收益在吞吐。800 个计时响应和 64 个预热响应全部返回 200。峰值计算名额 4，未拒绝或超时。批号、每条词元数、批量大小和整批词元数均已核对。[Web 归档](web.zip)含逐请求记录、容量快照和两张统计表。

复现实测配置时，分别将 `MAOMI_EMBEDDING_JEVEMBED_BATCH` 设为 0、1 并重启服务。以下参数中，CPU 名额、执行名额、批量上限和精度开关会影响其他嵌入模型。原本使用默认精度时，先保持精度不变验证自己数据上的效果。

```powershell
$env:MAOMI_EMBEDDING_CPU = "4"
$env:MAOMI_EMBEDDING_WORKERS = "2"
$env:MAOMI_EMBEDDING_BATCH = "4"
$env:MAOMI_EMBEDDING_PACKED = "1"
$env:MAOMI_EMBEDDING_JEVEMBED_BATCH = "1"
```

## 输出与回归

[52 次测量](records.zip)共记录 3,264 条结果，含筛选和重复输入。按上一轮采用的路径，KaLM 对照 `refSha256`，Qwen3 对照 `sha256`。每条向量的 FP32 字节摘要、输入键、维度、词元数均匹配，未截断。最终本地 NuGet 包又用每批 4 条重放 264 条，结果[逐组一致](selected.json)，这次重放与其他回归并行，不计性能。归档不含原文、稠密向量、密钥或权重。

[回归记录](regression.zip)包含 11 组 JevEmbed 测试，合计 156 项通过，含重复用例。批量测试覆盖原始 Safetensors 的 packed、单线程 FMA、禁用 FMA 并行三种模式，另测 GGUF 的 packed 模式。每种 14 项，含跨长度边界混排、截断与拒绝截断、顺序、重复文本、取消后恢复、独立会话和预算归还。Qwen3 的 1,024 词元末层隐藏状态最大绝对误差为 0.00084937，保持 0.001 上限。Runtime 343 项、CoreOnly 205 项、嵌入与 Web 调度回归通过。[独立包消费程序](consumer/Program.cs)验证 .NET 8、9、10、11 的两款模型。未重复 Linux、NativeAOT、近似索引、线上混合流量和长时稳定性测试。

## 复核与重测

在仓库根目录使用 Python 3.11 或更高版本。以下检查仅用标准库，依赖已归档的第九轮对照数据。

```powershell
$r = "benchmarks/Embedding.Cpu/round10"
python -B "$r/results.py"
python -B "$r/webcheck.py" --verify
python -B "$r/selected.py"
```

重新测量需要 .NET 11 SDK、numpy、psutil、tokenizers、[第八轮的输入和模型](../round8/README.md)，包括 `query-en.json`。使用空的实验目录和全新的结果目录。Web 脚本只监听回环地址，临时目录与模型在同一盘时复用硬链接。末行包路径替换为本地新打出的包。

```powershell
$env:EMBED_LAB = "G:/embed-lab"
dotnet build "$r/driver" -c Release
dotnet build src/Maomi.LLM.Web -c Release
python -B "$r/measure.py" screen
python -B "$r/measure.py" queries
python -B "$r/measure.py" docs
python -B "$r/results.py" --collect artifacts/r10 --output artifacts/r10-report
python -B "$r/webcheck.py"
python -B "$r/selected.py" --package artifacts/seventh/feed/Maomi.LLM.Runtime.Embedding.JevEmbed.0.1.5.nupkg
```

运行批量回归时，先构建 `tests/Maomi.LLM.JevEmbed.Tests` 的 Release 版本，然后执行以下命令。GGUF 使用模型根目录下各模型的 `maomi/jevembed-f32.gguf`。

```powershell
$jev = "tests/Maomi.LLM.JevEmbed.Tests/bin/Release/net11.0/Maomi.LLM.JevEmbed.Tests.dll"
foreach ($mode in "packed", "fma", "parallel") {
    dotnet $jev --suite batch --mode $mode --model-root "$env:EMBED_LAB/models"
}
dotnet $jev --suite batch-gguf --mode packed --model-root G:/models/maomi-bench
```
