# JevEmbed 第十四轮，四核 INT8 文档投影

这次给 KaLM Mini 和 Qwen3 0.6B 增加可选的 INT8 前馈层。两个模型在四核上对同一批 32 段文档各回放三次，六次都在 10 秒内完成。最慢的 Qwen3 一轮为 9.8884 秒，离目标只剩约 112 毫秒。对主要处理短问、内存紧张或沿用旧向量索引的服务，建议保留现有适配器。

## 时间和内存

| 模型 | FP32 三轮，秒 | INT8 三轮，秒 | 中位数变化 | 有效词元/秒 | 进程 CPU 时间变化 |
|---|---|---|---:|---:|---:|
| KaLM Mini | 11.5668、11.4147、11.0232 | 6.9556、7.0969、6.3719 | −39.06% | 670.54 → 1,100.40 | −42.89% |
| Qwen3 0.6B | 13.3058、13.4528、13.2577 | 9.8884、9.4632、9.4895 | −28.68% | 575.24 → 806.58 | −28.64% |

32 段共 7,654 词元，其中 24 段达到启用阈值。KaLM 中位数从 11.4147 秒降至 6.9556 秒，Qwen3 从 13.3058 秒降至 9.4895 秒。吞吐分别提高 64.11% 和 40.22%。[逐轮数据](rounds.csv)、[配对差异](paired.csv)、[中位数](summary.csv)和[时序与向量统计](records.zip)可离线复算。

| 模型 | 100 个短问 P95，毫秒 | 32 段测试的加载时间，毫秒 | 32 段测试的峰值工作集，MiB | 每模型额外权重预算 | 每会话额外工作区 |
|---|---:|---:|---:|---:|---:|
| KaLM Mini | 309.48 → 295.50 | 1,273.39 → 1,741.52 | 1,539.45 → 1,861.04 | 308.62 MiB | 5.05 MiB |
| Qwen3 0.6B | 356.65 → 357.04 | 1,517.83 → 1,892.80 | 1,890.04 → 2,148.15 | 250.61 MiB | 3.19 MiB |

- 100 个短问共 1,270 词元，全部走原 FP32 计算，P95 变化 −4.52% 和 +0.11%，都在 5% 增幅上限内。短问耗时变化包含运行噪声。即便只处理短问，启用此适配器也会在加载时打包权重。
- 预打包增加约 468 和 375 毫秒加载时间，同时提前读取了原文件中的前馈层权重。峰值工作集为各轮进程峰值的中位数，和运行时预算口径不同。最后一个租约退出并释放模型时清除预打包数组引用，临时区随会话工作区释放。计时进程中预算均归零，强制 GC 后两款 INT8 进程的工作集中位数仍有约 461 和 430 MiB，不能按预算归零推算操作系统立即收回的内存。
- Windows x64，i5-13600KF，逻辑核 0、2、4、6，.NET 11 Release 关闭分层编译，原始 Safetensors。每个进程 4 个 CPU 名额、4 个独立会话、8 个在途请求，单条 `Run`。每组每轮使用相同顺序，交替先跑 FP32 或 INT8。两边均用同一份运行库和[驱动](driver/Driver.csproj)，均开启 FP32 累加，仅切换适配器。两版分别取三轮中位数后相除。
- [驱动代码](../round10/driver/Program.cs)用两个预热输入按第一、第二、第一的顺序执行。计时包含分词、推理、输出构造，排除加载、预热、落盘和索引构建。P95 取模拟提交至完成的最近秩。这里测的是进程内 API，未测 INT8 HTTP、冷启动总时长或长期服务容量。

## 计算和接入

[完整 C# 示例](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/README.md#optional-int8-feed-forward-projections-for-document-indexing)使用 `JevEmbedRuntime.Qwen2Int8Adapter` 和 `Qwen3Int8Adapter`，要求 .NET 10 及以上、AVX2、FMA、AVX-VNNI 和 `AllowFp32Accumulation = true`。不支持时在载入阶段报告 `UnsupportedInstructionSet`。同一架构只注册一种适配器。原 `Load`、`Adapters`、Web 和已有的 FP32 选项均保持原行为。

[投影内核](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/JevInt8Projection.cs)沿输入维每 128 个值独立计算 FP32 比例，权重在加载时量化，激活在推理时量化。两者范围均为 −127 到 127。AVX-VNNI 指令需要无符号权重，故把每个权重加 128，再从每组点积减去 128 乘该组激活整数之和。每次处理三行和 16 个输出列，用 FP32 按组累加缩放结果。上投影直接与门投影的 SiLU 相乘。

单条输入含 EOS 达到 128 词元时，门、上、下投影切换到 INT8，注意力保持 FP32。Qwen3 最后一层沿用原路径。合批按每条输入分组，短文本相加达到 128 时会拆组。原 F32 文件继续保留，支持指定的 Safetensors 和 F32 GGUF，不能直接读取量化权重文件。

## 向量与检索

[向量对照](vectors.csv)涵盖 24 个进程的 1,584 条输出，包含三轮重复。基线逐条核对[历史参考](../round9/records.zip)，所有输入的维度、词元数、截断状态一致。100 个短问和 8 段短文在两个模式下逐字节相同。其余 24 段输出随精度改变，同模式跨轮结果逐字节一致。

| 模型 | 32 段最低余弦 | 最大分量差 | 4 篇长文最低余弦 | 英文检索首位命中 | MRR@10 | nDCG@10 | 前十集合平均重合率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| KaLM Mini | 0.998735 | 0.00945 | 0.998985 | 37/39 → 37/39 | 0.970085 → 0.970085 | 0.977716 → 0.977716 | 98.97% |
| Qwen3 0.6B | 0.997616 | 0.01167 | 0.997432 | 30/39 → 30/39 | 0.832367 → 0.831085 | 0.871758 → 0.870635 | 97.95% |

- 采用[计划](../PLAN.md)中 Q8 相对 F32 的余弦下限 0.995、范数偏差上限 0.0001、检索指标绝对下降上限 0.01。主组最大范数偏差小于 0.00000008。跨精度分量差超过同精度的 0.0001 限制，不能把两种模式视作等价。
- 从 MLQA 英文开发集取与这 32 个段落直接对应的全部 39 道题，每题一个相关段落。每题对 32 段做精确余弦排序。所有问题都短于 128 词元，39 条问题向量逐字节一致。两款模型均无首位变化，Recall@1、@5、@10 均不变。Qwen3 的 MRR@10 降低 0.001282，nDCG@10 降低 0.001124。样本有限，尚未覆盖生产语料的排序分布。
- [六组检索结果](retrieval/summary.csv)的第一位表示问题，第二位表示文档。O 为 FP32，N 为 INT8 适配器，M 为从零开始按偶数行保留旧向量、奇数行换成新向量的诊断组。[原始分数和标签摘要](retrieval/quality.zip)支持离线重新排序。[逐模型统计](retrieval/quality.json)列出精度与首位变化。
- [补充验证](extra.json)包括拼接的 988、983、961、989 词元长文及双语帮助集。帮助集 40 问、16 篇文档最长 22 词元，全部向量逐字节一致。中→中、中→英、英→中、英→英四个方向每组各 20 问，KaLM 首位命中依次为 15、17、16、17，Qwen3 为 15、14、15、16。该组只验证短文本兼容性。
- 迁移时按模型、版本、前缀、精度和内核配置隔离索引，重新生成文档向量并在目标语料上复测。GGUF 的 `Descriptor.Profile` 可取自文件元数据，两种模式可能相同。请使用 `model.Descriptor.ValidatedProfile!.ProfileName` 区分带 `.ffn-int8-128.v1` 后缀的配置。

## 回归和复现

[回归记录](regression.zip)包含程序集摘要、JevEmbed 测试和包消费者日志。.NET 11 包内 JevEmbed DLL 与本轮计时 DLL 的 SHA-256 一致。

- 168 项 JevEmbed 检查通过。[内核测试](../../../tests/Maomi.LLM.JevEmbed.Tests/Int8ProjectionTests.cs)以独立的标量量化和有符号点积为参考，覆盖舍入、极值、偏移修正、尾行、并行、SiLU、取消及工作区别名。原始文件和 GGUF 的 INT8 合批测试各 16 项，含 127、128、129 词元边界、截断、并发和释放后权重引用清理。
- [本地包消费者](consumer/Program.cs)在 .NET 8–11 的 262 词元样本上逐框架比对[第十三轮](../round13/regression.zip)的 FP32 输出摘要，全部匹配。.NET 10、11 成功使用 INT8，两款模型的文档余弦分别为 0.999108 和 0.999153。.NET 8、9、关闭 AVX-VNNI 的 .NET 11 以及未开启 FP32 累加的测试均按预期拒绝 INT8。
- 定向 Release 构建零警告、零错误。Runtime 343 项、CoreOnly 205 项、Runtime.Embedding 8 项、Embedding.Packed、Embedding.Cpu、Embedding.Web 及两款真实模型的原 Web 路径均通过。未重跑全解决方案、Linux、NativeAOT 或长时压力测试。未发布 NuGet 包。

离线核对使用 Python 3.11 及以上的标准库，依赖仓库中前几轮的归档。

```powershell
$r = "benchmarks/Embedding.Cpu/round14"
python -B "$r/verify.py"
```

新测量需准备[第十轮依赖和输入](../round10/README.md)，包括本地 MLQA 开发集解压目录、固定的英文预热、段落、问题和 `help.json`。在仓库根目录运行，确认 CPU 掩码符合本机拓扑。使用独立的空目录保存含文本和向量的私有文件。

```powershell
$env:EMBED_LAB = "G:/embed-lab"
$env:DOTNET_TieredCompilation = "0"
$work = "artifacts/r14-replay"
$out = "artifacts/r14-report"
dotnet build "$r/driver" -c Release
python -B "$r/measure.py" --prepare --source "$work/inputs"
python -B "$r/quality.py" --prepare "$work/inputs"
python -B "$r/measure.py" --run --source "$work/inputs" --work "$work/run" --models "$env:EMBED_LAB/models"
python -B "$r/measure.py" --retrieval --queries "$work/inputs" --work "$work/run" --models "$env:EMBED_LAB/models"
python -B "$r/measure.py" --collect --work "$work/run" --output $out
python -B "$r/quality.py" --collect "$work/run" --output "$out/retrieval"
python -B "$r/extra.py" --run --output $out
```

针对原始文件与 GGUF 的合批回归使用以下命令。包测试的 `$config` 应指向本地新包和依赖，使用独立包缓存。

```powershell
dotnet build tests/Maomi.LLM.JevEmbed.Tests -c Release
$jev = "tests/Maomi.LLM.JevEmbed.Tests/bin/Release/net11.0/Maomi.LLM.JevEmbed.Tests.dll"
dotnet $jev --suite kernels --mode packed
dotnet $jev --suite batch-int8 --mode packed --model-root "$env:EMBED_LAB/models"
dotnet $jev --suite batch-int8-gguf --mode packed --model-root G:/models/maomi-bench
dotnet $jev --suite batch-int8 --mode fma --model-root "$env:EMBED_LAB/models"
dotnet build "$r/consumer" -c Release --configfile $config
foreach ($v in 8,9,10,11) {
    dotnet "$r/consumer/bin/Release/net$v.0/Consumer.dll" "$env:EMBED_LAB/models" "$work/inputs"
}
```
