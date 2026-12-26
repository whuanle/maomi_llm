# JevEmbed 第十二轮，长文下投影分块

在四会话并发处理四篇接近 1,024 词元上限的文档时，两款模型三轮耗时均降低。KaLM Mini 的中位耗时降低 7.20%，Qwen3 0.6B 降低 1.92%。常规 32 段中仅一段能触发新分块，两款模型仍未达到 10 秒目标。

## 按文档长度比较

| 模型 | 负载 | 基线秒数 | 新版秒数 | 耗时变化 | CPU 时间变化 |
|---|---|---:|---:|---:|---:|
| KaLM Mini | 四篇长文 | 8.1113 | 7.5276 | −7.20% | −5.66% |
| Qwen3 0.6B | 四篇长文 | 9.0654 | 8.8912 | −1.92% | −2.38% |
| KaLM Mini | 常规 32 段 | 11.2016 | 11.2107 | +0.08% | +1.00% |
| Qwen3 0.6B | 常规 32 段 | 14.0975 | 13.6774 | −2.98% | −2.95% |

[四篇长文](longdocs/summary.csv)由固定英文 MLQA 段落按长度从大到小选取，段落之间用空行连接，每段最多用一次。分词后分别为 988、983、961、989 个词元，共 3,921 个词元。每个进程只提交这四个请求，检查执行区间重叠且没有截断。实测逐字节比较两版输出并检查有限值。[归档](longdocs/records.zip)保留输入键、执行时序、逐条和整批向量摘要。拼接测试用于测量长度效应，不评价检索质量。

[常规 32 段及 100 问](summary.csv)分别为 7,654 和 1,270 个词元，最多维持 8 个在途请求。32 段中只有 645 词元的一段达到分块阈值。KaLM 三轮分别慢 0.62%、0.08%、1.18%。共享主机存在频率和负载波动，不能把常规组的小幅变化直接归因于分块。见[各轮指标](rounds.csv)、[配对结果](paired.csv)和[原始记录](records.zip)。

## 短问延迟

按每轮 100 问的 P95 取中位数。KaLM 的三轮结果从 302.06 降到 299.12 毫秒，变化 −0.97%。Qwen3 首三轮超出 5% 上限，保留原始记录并[追加九轮](repeat.zip)。新增轮次沿用原三套顺序，每轮切换先运行的版本。十二轮中基线和新版各有六轮先运行。

| Qwen3 组别 | 基线 P95 毫秒 | 新版 P95 毫秒 | P95 变化 | 100 问总耗时变化 |
|---|---:|---:|---:|---:|
| 首三轮 | 354.42 | 373.50 | +5.38% | +10.43% |
| 追加九轮 | 370.63 | 372.07 | +0.39% | −1.04% |
| 全十二轮 | 369.39 | 372.44 | +0.82% | +0.57% |

短问不会进入分块路径。十二轮按每对 P95 变化取中位数为 +0.39%。本次按全十二轮两个版本的中位数判断，增幅在 5% 内。该结果无法保证其他主机上的尾延迟。

## 改动与适用条件

[下投影实现](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/JevWideProjection.cs)只改变相互独立的行和列的计算顺序。原来每 16 个输出列要遍历一次整个输入。KaLM 最长输入为 1,024 × 4,864 个 FP32 元素，大小为 19 MiB。现在先取最多 384 行，再取最多 512 个输入维度，跨多个 16 列面板复用这部分输入，单块有效数据最多 768 KiB。每个行块重新转置权重，较短输入上额外工作可能抵消收益。

- 仍要求 AVX2/FMA 并显式启用 `AllowFp32Accumulation`，仅在原有宽投影中，输入宽度至少 3,072、行数至少 640、当前工作线程至少分到 32 列时分块。两款模型对应的都是 FFN 下投影。若并行调度只分到 16 列，仍按原顺序遍历。
- 384 能被六行内核整除，只有最后一块可能有尾行。每个输出元素仍按原输入维度顺序累加。沿用每个工作线程 32 KiB 加 60 字节的栈空间，直接切分输入视图，不增加权重副本或会话缓冲区。默认精度、折叠上投影、Qwen3 最后一层和 Web 合批设置均保持原样。

### 单核下投影

[投影测试](probe/Program.cs)使用固定种子的 FP32 数据，按模型实际偏移摆放权重。逻辑核 4、单线程，每版四个进程，顺序为基线、新、新、基线、新、基线、基线、新。每个进程每种形状取五轮每次调用耗时的中位数，再按版本取四个进程的中位数。八种形状的输出摘要全部一致。见[毫秒数](micro.csv)和[进程记录](micro.zip)。

| 输入行数 | KaLM 4,864 → 896 耗时变化 | Qwen3 3,072 → 1,024 耗时变化 |
|---:|---:|---:|
| 645 | −3.06% | −0.47% |
| 768 | −6.96% | −2.93% |
| 896 | −9.50% | −4.15% |
| 1,024 | −11.40% | −5.90% |

## 内存访问与候选筛选

Windows 列出 LLCReference 和 LLCMisses，但当前进程没有系统性能分析权限，未采集硬件事件。[内存探针](memory/Program.cs)按 64 字节对齐，每行一个指针，随机成环后串行访问。五轮中位数如下。

| 工作集 | 32 KiB | 512 KiB | 2 MiB | 8 MiB | 128 MiB |
|---|---:|---:|---:|---:|---:|
| 纳秒/访问 | 0.986 | 3.527 | 4.603 | 68.108 | 82.398 |

8 MiB 的单轮结果为 41.22 至 76.70 纳秒，波动明显。四线程分区顺序读取 256 MiB、每轮 32 遍，AVX2 加和并校验，五轮中位数为 62.94 GiB/s。这两项只描述独立访问模式，无法推算推理时的缓存缺失率或实际带宽。

读取原始 Safetensors 的 8 字节头长度、JSON 头和张量相对偏移后，KaLM、Qwen3 对应投影权重起点模 64 分别为 8、24 字节。连续 32 字节加载时每两次有一次跨缓存行。尝试在栈上对齐复制四列后复用，前 12 段耗时从 4.8264、5.5927 秒增加到 4.8784、5.7792 秒，已放弃。另试了每 72、120 行分块，以及交换输入维度块与列面板循环、按 192 或 384 行分块。筛选版交换循环覆盖所有宽投影，最终版仅在上面的三个条件同时满足时改变遍历。

[初筛表](screen.csv)只包含实际回放前 12 段的基线与四个候选。384 行初稿仅做单线程投影测试。[筛选归档](screen.zip)包含五份独立实验补丁、内存探针数据、对齐与下投影样本，以及 120 条请求的时序和摘要。补丁分别基于 `dd4690d`，不能叠加。单次筛选存在尖峰，不计入正式收益。

## 计时与正确性

- Windows x64、i5-13600KF、.NET 11 Release、关闭分层编译，固定逻辑核 0、2、4、6，4 个 CPU 名额，4 个会话，每次单条 `Run`。使用同一个[驱动](../round10/driver/Program.cs)和原始 Safetensors，仅切换 JevEmbed 程序集。计时基线使用上一轮恢复后构建的运行时，源码与 `dd4690d` 一致。新版本地包的 .NET 11 DLL 与计时用 DLL 的 SHA-256 相同。
- 每组每版各三轮，轮换先后顺序。预热顺序为第一条、第二条、第一条。计时包含分词、推理、向量输出，排除加载、预热、落盘和索引构建。P95 按模拟提交至完成的最近秩计算。表中的变化为两个版本各自中位数之比减一。
- 120 条初筛、1,584 条常规对照及 1,800 条追加短问均匹配[第九轮](../round9/records.zip)选用的向量摘要。另有 48 条拼接长文直接比较两版 FP32 字节。以上共 3,552 条，含重复测量。
- [投影回归](../../../tests/Maomi.LLM.JevEmbed.Tests/WideProjectionTests.cs)增加 16 组行数和列数边界，包括 639、640、641、767、768、769、1,024 行，比较独立打包投影，检查非连续行、哨兵、过短的输出与预取消。另有 36 组 127 至 129 行、权重地址模 64 为 0、8 或 24 的直接与折叠投影。
- [回归归档](regression.zip)包含 9 组 JevEmbed 报告，共通过 128 项，含 1,024 词元边界、Safetensors 与 GGUF 合批、禁用 FMA 和禁用 AVX2 的回退。另通过 Runtime 343 项、CoreOnly 205 项、Runtime.Embedding 8 项、Embedding.Cpu、Embedding.Packed 和 Web 回归。真实模型 Web 测试覆盖两款模型的两种配置。
- .NET 8–11 Release 重新构建零警告、零错误，四个版本的本地包消费者均通过短问合批与逐条输出比较。针对 645 词元文档，[额外对照](package_check.py)用一个会话、四个 CPU 名额分别加载[第十轮本地包](../round10/selected.json)和新版的对应 DLL，八组输出在相同框架内逐字节一致。.NET 9、10 与 11 一致。.NET 8 对比 .NET 11，KaLM 与 Qwen3 的最大绝对差分别为 1.57×10⁻⁷、4.82×10⁻⁷，旧包也有同样差异。
- 没有进行 Linux、NativeAOT、长时间稳定性或全解决方案验证。未发布 NuGet 包。

## 复核

在仓库根目录执行下列命令。离线复算只需 Python 3.11 以上标准库。

```powershell
$r = "benchmarks/Embedding.Cpu/round12"
python -B "$r/verify.py"
```

重新计时使用[第十轮环境](../round10/README.md)中的英文 MLQA、模型、Python 依赖和 .NET 11 SDK。将 `$base`、`$new` 指向两版单独保存的 Release DLL，选择尚不存在的实验与汇总目录。在其他 CPU 上需要核对逻辑核拓扑。单线程投影和整机测试分开运行。

```powershell
$env:EMBED_LAB = "G:/embed-lab"
$env:DOTNET_TieredCompilation = "0"
$env:DOTNET_PROCESSOR_COUNT = "4"
$work = "artifacts/r12-replay"
$out = "artifacts/r12-checked"
dotnet build "$r/../round10/driver" -c Release
dotnet build "$r/probe" -c Release
dotnet build "$r/memory" -c Release
$proc = Get-Process -Id $PID
$mask = $proc.ProcessorAffinity
try {
    $proc.ProcessorAffinity = 0x55
    dotnet "$r/memory/bin/Release/net11.0/Memory.dll"
    python -B "$r/../round11/compare.py" --base $base --new $new --output "$work/measure"
    python -B "$r/../round11/results.py" --collect "$work/measure" --output $out
    python -B "$r/longdocs.py" --base $base --new $new --output "$out/longdocs"
    python -B "$r/repeat.py" --source "$work/measure" --output $out
    $proc.ProcessorAffinity = 0x10
    python -B "$r/micro.py" --base $base --new $new --output $out
} finally {
    $proc.ProcessorAffinity = $mask
}
```

另行核对本地包时，用独立 NuGet 缓存和指向新包、依赖包的配置构建 [package](package/Package.csproj)。`$oldPackage` 为第十轮归档摘要对应的原始 nupkg 文件。`package_check.py` 使用上述常规实验生成的临时 TSV，结束后只输出摘要和数值差异。

```powershell
dotnet build "$r/package" -c Release --configfile $config
python -B "$r/package_check.py" --source "$work/measure" --models "$env:EMBED_LAB/models" --baseline $oldPackage
```
