# JevEmbed 第十七轮，降低分词器初始化开销

本轮只改了分词器加载和测试。原模型、分词器、映射 INT8 文件的完整性检查沿用[第十六轮](../round16/README.md)。无需更新索引、权重文件或应用配置。

## 加载与首篇

同一探针比较 `8bdd24a` 和本轮 JevEmbed DLL。Windows x64、i5-13600KF、逻辑核 0、2、4、6，.NET 11 Release，关闭分层编译，允许 FP32 累加。每个配置用新进程交替执行旧版和新版，三轮取中位数。18 组配对中每组的加载都更快。加载时间的改善小于分配量的改善，因为读取和验证主模型仍占大部分时间。

| 模型和输入格式 | 加载，毫秒 | 加载变化 | 加载阶段托管分配，MiB | 加载后私有内存，MiB | 加载至首篇完成，毫秒 |
|---|---:|---:|---:|---:|---:|
| KaLM，Safetensors FP32 | 1279 → 1243 | −2.84% | 56.69 → 21.04 | 70.99 → 39.33 | 1859 → 1833 |
| KaLM，Safetensors 映射 INT8 | 1456 → 1419 | −2.54% | 56.68 → 21.06 | 71.66 → 40.00 | 1776 → 1718 |
| KaLM，GGUF 映射 INT8 | 1456 → 1419 | −2.55% | 56.09 → 20.45 | 68.34 → 36.67 | 1755 → 1718 |
| Qwen3，Safetensors FP32 | 1502 → 1474 | −1.86% | 57.23 → 21.59 | 72.34 → 40.57 | 2240 → 2195 |
| Qwen3，Safetensors 映射 INT8 | 1661 → 1595 | −4.01% | 57.22 → 21.59 | 72.54 → 41.09 | 2161 → 2111 |
| Qwen3，GGUF 映射 INT8 | 1642 → 1594 | −2.89% | 56.11 → 20.49 | 68.97 → 37.39 | 2148 → 2105 |

[计时程序](probe/Program.cs)单独度量 `ModelLoader.Load`。加载完成后读取进程累计托管分配量的差值和 Windows 私有字节数，随后创建单个会话并直接执行 262 词元的第一篇文档。与上轮不同，这里没有短问预热。合计列先逐轮相加，再取中位数，排除进程启动、准备输入、测量及计算摘要的时间。原始记录中的 `first` 计时在生成向量摘要前结束，分配与内存采样在摘要生成后完成，故只报告加载阶段的分配量和私有内存。

各配置首篇本身的中位数变化为 −1.46% 至 +2.39%。两款模型的映射 GGUF 首篇从 299 到 301 毫秒及 499 到 511 毫秒。三轮样本很少，不能由此推断稳态推理速度。加载后的私有内存也不能代表长期工作集或峰值。模型和会话的受控内存预算保持不变。系统文件缓存可能已热，未测冷盘。

## 开销分解

另用 12 个新进程分别测原始 Safetensors 的完整 SHA-256 校验、INT8 文件校验及映射、从内存中的已验证 JSON 构建分词器。三个阶段依次执行，分词器一列排除读取及验证 JSON。分项测试独立于上表，无法直接相加还原加载总时间。

| 模型 | 主文件，毫秒 | INT8 文件，毫秒 | 分词器，毫秒 | 分词器耗时变化 | 分词器托管分配，MiB |
|---|---:|---:|---:|---:|---:|
| KaLM Mini | 1073 → 1092 | 183 → 186 | 141.00 → 97.10 | −31.13% | 44.71 → 9.07 |
| Qwen3 0.6B | 1311 → 1322 | 149 → 147 | 142.78 → 105.96 | −25.79% | 44.72 → 9.09 |

[新加载逻辑](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/QwenTokenizer.cs)顺序读取 UTF-8 JSON，只有很小的附加词元列表使用 `JsonDocument`。临时词表以原始字节的偏移和长度为键，按内容比较。两份冻结文件的词条编号连续，前 256 项是字节字符，每条合并的结果编号等于顺序号加 256。加载时逐项核对编号与左右两部分的完整字节拼接，省去词条、左右两部分和拼接结果的大量临时字符串。这依赖固定导出文件中相同的 JSON 转义方式，不能直接套用到任意 BPE 词表。

## 正确性和复核

- [原始记录](startup.jsonl)和[三轮汇总](startup.csv)包含 36 个完整加载进程和 12 个分项进程。汇总中 `lower` 表示三轮中新版数值更小的次数。相同模型和模式下两版的首篇向量逐字节一致。Safetensors 另对照[第十四轮](../round14/README.md)存档。GGUF 与 Safetensors 的首篇向量在旧版就有差异，分别验证各自的基线。
- [全表测试](../../../tests/Maomi.LLM.JevEmbed.Tests/TokenizerLoadTests.cs)用旧的字符串查表方法独立还原每个模型的 151,643 个词条、151,387 条合并规则、字节字符和附加词元，并验证预取消。现有 87 项分词测试包含特殊词元、截断、非法输入和边界。另重跑 39 条检索查询、4 篇长文和 56 条双语帮助输入，[补充结果](extra.json)与上轮一致。
- [回归记录](regression.zip)包含 345 项 JevEmbed 检查、本地 NuGet 包摘要和 Web 路径验证。[多进程检查](sharing.json)复用上轮的消费者，在 .NET 8 和 9 验证拒绝不支持的 INT8 配置，在 .NET 10 和 11 核对映射输出。未测 Linux、NativeAOT、长时负载和全解决方案。

使用 Python 3.11 及以上的标准库，在仓库根目录离线复核。

```powershell
$r = "benchmarks/Embedding.Cpu/round17"
python -B -S "$r/verify.py"
```

重新计时需要[第十六轮的输入和缓存](../round16/README.md#正确性与复测)、两个冻结 GGUF 文件和 `8bdd24a` 的 .NET 11 Release 运行库。确认本机 CPU 拓扑与掩码一致，将旧版 JevEmbed DLL 放到 `$work/base`，使用不存在的报告目录，避免覆盖已有测量。

```powershell
$work = "artifacts/r17-replay"
$old = "$work/base/Maomi.LLM.Runtime.Embedding.JevEmbed.dll"
dotnet build "$r/probe" -c Release
python -B -S "$r/startup.py" --base $old --output "$work/report" --models G:/embed-lab/models --gguf G:/models/maomi-bench --cache artifacts/r16-replay/cache --inputs artifacts/r16-replay/inputs
dotnet build tests/Maomi.LLM.JevEmbed.Tests -c Release
$jev = "tests/Maomi.LLM.JevEmbed.Tests/bin/Release/net11.0/Maomi.LLM.JevEmbed.Tests.dll"
dotnet $jev --mode packed --suite tokenizer-load --model-root G:/models/maomi-bench
dotnet $jev --mode packed --suite tokenizer --model-root G:/models/maomi-bench --audit artifacts/embedding-family-split/jevembed-tokenizer-audit-goldens.json
```
