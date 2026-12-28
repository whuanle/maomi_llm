# BERT 与 MiniLM 的词表加载、投影和兼容性

2026-12-26，Windows x64，i5-13600KF 的逻辑 CPU 12，单进程、单会话、单个 CPU 许可，.NET 11 Release，关闭分层编译。以下消融用来判断单项改动的效果。正式的四核对照见[本轮汇总](summary.csv)。

## 加载词表

旧版先将词元编号按字符串排序，再用二分查找。现在 [Bert](../../../src/Maomi.LLM.Runtime.Embedding.Bert/BertWordPieceTokenizer.cs) 和 [MiniLM](../../../src/Maomi.LLM.Runtime.Embedding.MiniLM/BertWordPieceTokenizer.cs) 在加载时按词元原始顺序建立开放寻址表。槽位冲突时，按 UTF-16 码元逐一比较字符串，不相等才往后探测。哈希值只用于进程内寻址，查嵌入矩阵时仍用原词表编号。ID 0 单独判断，允许最大编号 65,535。每个词元两个 `ushort` 槽位，数组内容仍占每词元 4 字节。30,522 个词元共 122,088 字节，不含数组头和原词表。重复词检查、词表身份校验、大小写规则、特殊标记和截断规则保持不变。

每款模型用同一份 Safetensors 权重。对比第二轮快速路径和只改词表索引的构建，交替运行，按进程采集。每列为同组中位数。加载计时只包围 `ModelLoader.Load`，未强制清空系统文件缓存。加载与首次推理之和按每个进程相加再取中位，未计进程启动和会话创建。

| 模型 | 旧加载 ms | 新加载 ms | 缩短 | 加载更快的配对 | 加载与首次推理之和 ms | 热态工作集 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GTE-small | 119.18 | 103.08 | 13.5% | 8/8 | 290.35 → 275.09 | 176.31 → 176.10 |
| MiniLM-L6-v2 | 116.57 | 95.40 | 18.2% | 7/8 | 252.80 → 234.22 | 133.13 → 133.00 |
| BGE-small-en-v1.5 | 111.71 | 102.40 | 8.3% | 8/8 | 300.27 → 296.36 | 217.29 → 217.11 |

每个进程预热 6 条，再计时 24 条真实查询或 3 段文档。每个场景四对新旧进程，按 r0、r1、r2、r0 取各轮开头的样本。24 对进程共比较 324 次输出，含重复输入，向量字节、维数、输入标识、词元数和截断状态全部一致。下表按各轮**整组**用时中位数计算。GTE 查询和 MiniLM 文档出现回退，未观察到一致的热态提速。词表改动的主要收益在加载。第二轮 GTE 在查询和建库上距 ORT 约 1.7% 和 2.5%，不能用加载收益推断热态差距已经消除。

| 模型 | 24 问 ms | 查询吞吐倍率 | 3 段 ms | 文档吞吐倍率 |
| --- | ---: | ---: | ---: | ---: |
| GTE-small | 413.70 → 425.31 | 0.973 | 686.21 → 679.33 | 1.010 |
| MiniLM-L6-v2 | 211.60 → 200.07 | 1.058 | 265.66 → 269.09 | 0.987 |
| BGE-small-en-v1.5 | 551.08 → 536.63 | 1.027 | 664.49 → 649.54 | 1.023 |

[原始数据](../../../tests/Maomi.LLM.Embedding.Packed.Tests/round3/wordpiece.csv)中 `wordpiece` 为词表实验，`alignment` 为下节对齐实验。`metadataSha256` 对按输出顺序的标识、词元数和截断三元组做摘要。复跑词表实验时，将两个带 `-p:Candidate=true` 的 [Embedding.Cpu](../Embedding.Cpu.csproj) 构建目录及[首轮语料](../run.py)目录传给[脚本](../../../tests/Maomi.LLM.Embedding.Packed.Tests/round3/wordpiece.py)，最后一个参数是十六进制核掩码。

```powershell
python tests/Maomi.LLM.Embedding.Packed.Tests/round3/wordpiece.py G:/embed-r3/old G:/embed-r3/bertdev/index G:/embed-lab G:/embed-r3/bertdev/replay 1000
```

## 投影与 FFN 的取舍

以[投影微测](../../../tests/Maomi.LLM.Embedding.Packed.Tests/round2/Probe.cs.in)为基础，分别改写六行主循环并调整矩阵形状。每种形状对比 6、12、13、16、24、32、60、64 行。各变体先逐字节核对输出，然后交错运行 7 轮。按每个行数的中位用时计算基线与变体之比，再取八种行数的中位。下表大于 1 表示更快。前三组矩阵分别覆盖隐藏层投影、FFN 扩展和 FFN 收缩。

| 输入宽度 × 输出宽度 | 分离后 3 行指针 | 加上递减计数 | 展开 2 次 | 展开 4 次 | 固定宽度 | 固定宽度及展开 2 次 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 384 × 384 | 0.997 | 1.001 | 0.867 | 0.813 | 0.995 | 0.874 |
| 384 × 1536 | 0.998 | 0.997 | 0.898 | 0.838 | 0.998 | 0.901 |
| 1536 × 384 | 1.003 | 1.007 | 0.860 | 0.805 | 0.968 | 0.868 |

还尝试按归约维度切成 128、192、256、384、512、768 项，减少每次读入的权重范围，但会写回中间和。[分块原始数据](../../../tests/Maomi.LLM.Embedding.Packed.Tests/round3/blocking.csv)中 1536 × 384 收缩层的倍率为 0.945 至 0.989。固定面板内存并让起始地址 64 字节对齐时，GTE 四轮各 32 问吞吐为 0.956 倍，各 6 段为 1.042 倍。以上方案均未进入生产代码。

## 回归

[数学与分词检查](../../../tests/Maomi.LLM.Embedding.Packed.Tests/MathChecks.cs)使用 65,536 词的合成词表，按每组 256 词验证全部编号、未命中、重复首词和重复普通词。投影含步幅与尾行共检查 734,160 个值，GELU 和指数最大绝对误差分别为 4.77e−7、5.96e−8。

[真实权重回归](../../../tests/Maomi.LLM.Embedding.Packed.Tests/round3/real.csv)包含 BGE 中英文、E5、GTE 和 MiniLM 的 Safetensors，以及 MiniLM F32、F16、Q8_0 三份 GGUF。两种适配器共 16 组，单条与批量数值相同，默认和快速适配器最大分量绝对差 5.44e−7。包括超长拒绝、截断、批内顺序、双会话一致性、释放后资源计数归零。取消使用定时器，8 个快速路径中 7 个观察到取消，MiniLM F32 GGUF 这一轮未触发取消。回归与构建共享 CPU，表内耗时只用于诊断。

## 本地包与跨框架验证

使用独立的预发布版本 `0.1.5-embedr3.639338668436617752`，仅在本机打包。Release 版本 Runtime、Embedding 契约、Bert、MiniLM、Encoders 和 JevEmbed 六包各含 net8.0 至 net11.0 四套 DLL。独立[消费工程](../../../tests/Maomi.LLM.Embedding.Packed.Tests/round2/Consumer.cs.in)直接引用四个实现包，由 NuGet 解析两个基础包。在隔离目录还原，四目标编译均为 0 警告、0 错误。

[二进制检查](../../../tests/Maomi.LLM.Embedding.Packed.Tests/round3/platform.sha256)逐一比较包内 DLL、项目输出、消费者输出以及两份 NativeAOT 的托管输入，确认相同目标的二进制内容完全一致。从 24 个 PDB 核对 [145 份本地源文件](../../../tests/Maomi.LLM.Embedding.Packed.Tests/round3/sources.sha256)，包括两个分词器和 Encoders 的 `EncoderMath.cs`。源码摘要按工作树实际字节计算，换行转换会改变摘要。

四个 JIT 和两个 .NET 11 Windows x64 NativeAOT 消费者依次加载 [12 份 Safetensors、3 份 MiniLM GGUF 和 2 份 JevEmbed GGUF](../MODELS.md)。每份各运行 9、16、33 词元输入。使用 `ModelLoader` 和公开会话接口，Bert、MiniLM 注册 `PackedAdapter`，其余使用原适配器，全部开启 `AllowFp32Accumulation`。四个 JIT 和指定 `IlcInstructionSet=avx2` 的 AOT 实际选择了 FP32 FMA，未指定 ISA 的 AOT 观察到自动回退。原生程序还要求 `RuntimeFeature.IsDynamicCodeSupported=false`。

| 运行时 | 模式 | 通过 | 最大分量绝对差 | 最小余弦 | 最大单位范数偏差 |
| --- | --- | ---: | ---: | ---: | ---: |
| 8.0.30 | jit | 51/51 | 5.15953e-07 | 0.99999999998825 | 6.127e-08 |
| 9.0.19 | jit | 51/51 | 4.45172e-07 | 0.99999999999483 | 6.7021e-08 |
| 10.0.11 | jit | 51/51 | 4.45172e-07 | 0.99999999999483 | 6.7021e-08 |
| 11.0.0 | jit | 51/51 | 4.45172e-07 | 0.99999999999483 | 6.7021e-08 |
| 11.0.0 | avx2 | 51/51 | 4.45172e-07 | 0.99999999999483 | 6.7021e-08 |
| 11.0.0 | portable | 51/51 | 9.35048e-07 | 0.99999999996345 | 7.0478e-08 |

[306 条检查](../../../tests/Maomi.LLM.Embedding.Packed.Tests/round3/platform.csv)均对照[首轮 length 基准](../results/indexes.csv)，先校验向量文件摘要。MiniLM 每个 GGUF 使用各自精度的参考，JevEmbed F32 GGUF 对照同源 Safetensors。门槛为最大分量绝对差 ≤ 1e−4、余弦 ≥ 0.99999、单位范数偏差 ≤ 1e−4，同时核对词元数、截断、维度和释放后的预算。这里仅检验平台和包兼容性，语料检索与性能另测。

复测使用 PowerShell 7、本地前置数据和独立输出目录。沿用[第二轮脚本](../../../tests/Maomi.LLM.Embedding.Packed.Tests/round2/platform.ps1)，本次在临时副本中将预发布标记从 `embedr2` 改为 `embedr3`、MSBuild 并行度和 `DOTNET_PROCESSOR_COUNT` 均置 1。以下命令直接复用原脚本，每次生成新的本地包版本和二进制摘要。`lab` 保留首轮模型和长度基准的 CSV、BIN，`jev` 含两款 JevEmbed 对应的 `maomi/jevembed-f32.gguf`。

```powershell
$tests = 'tests/Maomi.LLM.Embedding.Packed.Tests'
$dir = 'G:/embed-r3/bertdev/replay-platform'
& "$tests/round2/platform.ps1" -r $dir -lab G:/embed-lab -jev G:/models/maomi-bench -cache G:/.nuget/packages -mask 0x1000
python "$tests/round3/audit.py" $dir "$dir/report"
```

第三轮集成回归在另外两个逻辑核执行同一组真实权重检查。MiniLM F32 GGUF 在自动 FP32 和关闭 FMA 两种配置均观察到计时取消，随后可继续请求。见[集成记录](regression.txt)。取消定时器可能晚于一次推理完成，不能据此测算取消响应时间。
