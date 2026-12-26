# JevEmbed 第十六轮，共享只读 INT8 权重

**建议在多进程常驻的文档编码服务中使用映射。** 先在部署阶段导出权重，每个工作进程加载时校验并映射同一份文件。短问预热后的首篇长文更快，每个进程也省下约 240 至 303 MiB 私有内存。只跑短问或加载完就跑一批的进程，优先保留[上轮的按需打包](../round15/README.md)。本次校验增加的加载时间超过了首篇节省的时间。

## 四核实测

以下各表均为同一个 .NET 11 Release 程序的普通 INT8（`base`）→ 映射 INT8（`new`）。Windows x64，i5-13600KF，逻辑核 0、2、4、6，关闭分层编译，原始 Safetensors，每组交替先后顺序，三轮各开新进程。计时前校验过权重文件，操作系统文件缓存可能已热。未测冷盘。

| 32 段文档 | 单进程私有内存，MiB | 窗口内托管分配，MiB | 峰值工作集，MiB | 推理窗口，秒 | 加载、预热与推理之和，秒 |
|---|---:|---:|---:|---:|---:|
| KaLM Mini | 527.47 → 224.83 | 309.05 → 0.44 | 1848.89 → 1859.21 | 5.870 → 5.772 | 7.497 → 7.551 |
| Qwen3 0.6B | 523.04 → 282.81 | 251.05 → 0.45 | 2137.31 → 2148.32 | 9.126 → 9.016 | 11.073 → 11.108 |

32 段共 7,654 词元。四个独立会话，四个 CPU 名额，最多八个请求在途，每次调用单条 `Run`。先用两个短问按第一、第二、第一的顺序预热，再测分词、推理和结果构造。普通 INT8 的首次打包在窗口内。三轮中位数下降 1.68% 和 1.21%，样本不足以认定吞吐稳定提升。映射时文档加载分别多用 170 和 137 毫秒。

私有内存在推理结束、模型和会话仍打开时读取 Windows `PrivateMemorySize64`。托管分配为实测窗口内进程累计分配量。文件映射页仍可进入工作集，两款模型的峰值工作集分别增加约 10 和 11 MiB。各配对的受控内存预算高水位相同。各列独立取三轮中位数，合计先按轮相加，未计进程启动、输入准备、会话创建和线程池准备。

| 100 个短问，共 1,270 词元 | 私有内存，MiB | 推理窗口，秒 | 加载、预热与推理之和，秒 |
|---|---:|---:|---:|
| KaLM Mini | 224.28 → 224.56 | 2.894 → 2.978 | 4.508 → 4.784 |
| Qwen3 0.6B | 281.95 → 282.27 | 3.657 → 3.633 | 5.599 → 5.706 |

短问沿用 FP32，普通 INT8 无需打包。映射在加载时仍会完整读取并验证文件。参见[逐轮结果](rounds.csv)、[配对差异](paired.csv)和[中位数](summary.csv)。

## 首篇和后续请求

单会话保留四个 CPU 名额，短问预热后连续调用四次相同的 262 词元文档。后续列先取后三次的中位数，再取三轮中位数。详见[逐轮结果](first.csv)和[汇总](first-summary.csv)。

| 模型 | 加载，毫秒 | 首篇，毫秒 | 首篇变化 | 后续，毫秒 | 加载、预热与首篇之和，毫秒 |
|---|---:|---:|---:|---:|---:|
| KaLM Mini | 1260 → 1435 | 347.36 → 241.70 | −30.42% | 202.24 → 193.48 | 1962.39 → 2026.57 |
| Qwen3 0.6B | 1490 → 1628 | 491.80 → 389.94 | −20.71% | 342.62 → 345.68 | 2417.94 → 2455.33 |

## 部署和双进程验证

[调用示例](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/README.md#share-prepacked-int8-weights-between-workers)使用普通 INT8 模型的 `ExportInt8Weights` 导出一次，再用 `CreateQwen2Int8Adapter` 或 `CreateQwen3Int8Adapter` 指定文件。默认加载、Web 和普通 INT8 适配器均不自动写盘。单次[导出记录](export.csv)中，KaLM 文件 308.60 MiB，耗时 711 毫秒，Qwen3 文件 250.59 MiB，耗时 532 毫秒。耗时含打包、校验和刷盘，另需加载原始模型。

[读写实现](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/JevInt8File.cs)按层写入 gate、up、down 三个矩阵，无文件头。导出占一个会话配额和一个 CPU 许可，复用单矩阵缓冲区，同目录临时文件校验通过后再改名，拒绝覆盖。加载仍需原始 F32 模型。映射模式校验主文件与 INT8 文件全量 SHA-256，GGUF 仅接受固定导出版本。缺失或损坏直接报错。文件在所有会话关闭前须保持不可变。

[双进程测试](sharing.json)用 .NET 11 本地包，每个进程只创建一个会话，直接编码同一篇 262 词元文档。第一个进程保持模型打开，等第二个完成后再依次重跑和退出。两个进程的结果均与参考一致，首进程退出后第二个仍能继续使用原会话。

| 模型 | 两个进程首篇后的私有内存之和，MiB | 减少，MiB |
|---|---:|---:|
| KaLM Mini | 819.95 → 223.30 | 596.64 |
| Qwen3 0.6B | 732.09 → 251.84 | 480.25 |

这是一次独立的长文测试，先后读取两个进程的计数器，未预热短问。映射时长文可以跳过原始 FP32 前馈矩阵的部分读取。混合负载中的短问会访问这些权重。共享页可能同时计入多个进程的工作集，因此不能将工作集相加来估算物理内存。

## 正确性与复测

[36 个进程的记录](records.zip)中 1,632 条输出与[第十四轮 INT8](../round14/README.md)逐条匹配，计数含三轮和重复调用。另复核 39 条 MLQA 查询、4 篇 961 至 989 词元长文和 56 条双语帮助输入，[补充结果](extra.json)与上轮一致。原模型、内核与配置相同时，普通和映射 INT8 可复用同一 INT8 索引。FP32 迁移到 INT8 仍需独立索引和检索评估。

[回归记录](regression.zip)包含 254 项 JevEmbed 检查、程序集摘要、查询摘要、本地包和 Web 日志。覆盖 Safetensors、GGUF、文件损坏、取消与临时文件清理、预算、会话并发和释放。映射适配器在 .NET 8、9 拒绝加载，.NET 10、11 使用 AVX2、FMA、AVX-VNNI 和 FP32 累加。Web 回归覆盖现有服务路径。未测 Linux、NativeAOT、长期运行或全解决方案。

在仓库根目录用 Python 3.11 以上标准库复核归档，保留仓库中的历史报告。

```powershell
$r = "benchmarks/Embedding.Cpu/round16"
python -B -S "$r/verify.py"
```

实测需准备[第十四轮输入和依赖](../round14/README.md#回归和复现)，确认本机拓扑适用掩码 `0x55`。每次使用独立空目录。导出拒绝覆盖已有权重。以下命令重跑四核计时并生成新的 CSV 和记录归档。

```powershell
$env:EMBED_LAB = "G:/embed-lab"
$env:DOTNET_TieredCompilation = "0"
$env:DOTNET_PROCESSOR_COUNT = "4"
$work = "artifacts/r16-replay"
$out = "$work/report"
$models = "$env:EMBED_LAB/models"
$app = "$r/driver/bin/Release/net11.0/Driver.dll"
New-Item -ItemType Directory $out -Force | Out-Null
dotnet build "$r/driver" -c Release
python -B "$r/../round14/measure.py" --prepare --source "$work/inputs"
dotnet $app export $models "$work/cache" > "$out/export.csv"
python -B "$r/compare.py" --run --models $models --source "$work/inputs" --cache "$work/cache" --work "$work/run"
python -B "$r/compare.py" --collect --work "$work/run" --output $out
```

双进程测试使用本轮打出的本地包。令 `$config` 指向包含该包和依赖的 NuGet 配置，使用独立的包缓存。

```powershell
dotnet build tests/Maomi.LLM.JevEmbed.Tests -c Release
$jev = "tests/Maomi.LLM.JevEmbed.Tests/bin/Release/net11.0/Maomi.LLM.JevEmbed.Tests.dll"
dotnet $jev --suite mapped --mode packed --model-root $models
dotnet $jev --suite mapped-gguf --mode packed --model-root G:/models/maomi-bench
dotnet $jev --suite mapped --mode fma --model-root $models
dotnet build "$r/consumer" -c Release --configfile $config
python -B "$r/sharing.py" --models $models --cache "$work/cache" --source "$work/inputs" --output $out
```
