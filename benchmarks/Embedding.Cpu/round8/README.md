# JevEmbed 第八轮，正式版与 R3 的差距

[上轮](../round7/README.md)确认 Git 正式基线与 R3 的长文速度差距很大。本轮将影响 JevEmbed 的三个计算改动单独移入运行库，保留现有 CPU 开关，公共计算源码不变。对照基线为 `6c016250a3ce201fe1d18bdbe79b723d5c9d3358`，候选核心代码为 `c263354`。

## 结果

以下均使用原始 Safetensors、四个 CPU 许可和 FP32 选项。[三轮中位数](summary.csv)中的建库耗时是 32 段文本生成全部向量的墙钟时间，含分词、编码、归一化与结果构造，不含加载、预热、落盘或构建 ANN 索引。短问 P95 包含模拟的等待时间。各版本参考[逐轮结果](rounds.csv)。

| 模型 | 版本 | 建库秒数 | 词元/秒 | 建库 CPU 秒 | 建库峰值 MiB | 百问 P95 毫秒 |
|---|---|---:|---:|---:|---:|---:|
| KaLM | 正式基线 | 18.6479 | 410.45 | 72.531 | 1541.78 | 305.283 |
| KaLM | 本轮移植 | 10.9807 | 697.04 | 42.906 | 1542.32 | 288.769 |
| KaLM | R3 复测 | 11.0112 | 695.11 | 42.797 | 1543.33 | 288.750 |
| Qwen3 | 正式基线 | 21.4343 | 357.09 | 83.812 | 1897.20 | 351.248 |
| Qwen3 | 本轮移植 | 13.8534 | 552.50 | 54.078 | 1897.61 | 349.256 |
| Qwen3 | R3 复测 | 13.8953 | 550.83 | 54.125 | 1895.18 | 340.375 |

KaLM、Qwen3 的建库耗时分别减少 41.12% 和 35.37%。与 R3 同期复测相差不到 0.4%，不足以据此判断两者谁更快。短问 P95 分别下降 5.41% 和 0.57%，符合退化不超过 5% 的限制。32 段各自 10 秒的目标仍差 0.98 秒和 3.85 秒。两款模型都在显式开启 FP32 时保留本轮优化，默认精度不变。

## 单项对照

下表为独立追加的一轮筛选，三种候选每次只开一项。与同组基线比较，百分比不可相加。总时间受缓存、分支、线程可用性和测量顺序影响。

| 32 段建库秒数 | 同期基线 | 仅分组查询注意力 | 仅宽下投影 | 仅向量化 SiLU |
|---|---:|---:|---:|---:|
| KaLM | 18.8958 | 13.4772（−28.68%） | 17.5146（−7.31%） | 17.5407（−7.17%） |
| Qwen3 | 21.2384 | 15.4449（−27.28%） | 20.6655（−2.70%） | 20.2747（−4.54%） |

- [分组查询注意力](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/JevGqaAttention.cs)从 32 个词元起生效。按 KV 头打包旋转后的键和原始值，同组查询头共享。每块最多 6 个查询、16 个键，Qwen3 根据绝对位置屏蔽未来词元。末层只算最后一个查询时仍能看到完整前缀。KaLM 双向可见。这项对长文的作用最大。
- [宽下投影](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/JevWideProjection.cs)用于至少 128 行、输入宽度 3072 或 4864 的 FFN 下投影。每次转置最多 512 个输入维度与 16 列权重，6 行复用，分块累加。Qwen3 最后一层仍沿用原规约次序，确保完整追踪和单行调用一致。注意力输出投影的 2048 宽度不进入新路径。
- [门控 SiLU](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/JevEmbedProjection.cs)每次处理 8 个值，使用负指数近似。短问仅 6–23 个词元，只有这项优化直接生效。没有常驻的重排权重副本。GQA、SiLU 和宽投影各自临时栈空间约 32 KiB，宽投影另有最多 60 字节的对齐余量。
- [分派](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/JevEmbedModel.cs)要求 AVX2、FMA 和显式开启 `EngineOptions.CpuKernels.AllowFp32Accumulation`。Web 使用已有的 `MAOMI_EMBEDDING_PACKED=1`，默认 0。此配置对整个嵌入服务生效，也影响 BERT 系和 MiniLM。需要仅给 JevEmbed 开启时可以对其单独创建的 C# 加载器设置选项。

## 正确性和适用范围

1. 三轮共 792 条移植版向量，含重复输入。全部与实测 R3 和历史 R3 存档逐字节相同。与旧正式版的 FP32 路径比较，最小余弦为 0.9999999999936，最大分量绝对误差 4.85e-7 以内。FP32 的规约顺序和负指数实现有变化，不能假设与旧正式版字节一致。
2. 每轮在 32 个文档块上对 100 个问题做 FP64 精确余弦排序。新查询配旧文档、旧查询配新文档、新查询配新文档以及新旧查询分别配交替替换一半的文档，有序 Top-10 与原排序均一致。结果限于该语料，不涵盖近似索引或带相关性标注的召回率。
3. 关闭 FP32 后另跑一轮，264 条向量与旧正式版相同设置下逐字节一致。[分词核验](tokenizer.csv)独立比较正式基线、移植版和 R3 的 C# 输出与 Hugging Face Tokenizers 的词元 ID 序列。每模型每版本 132 条输入、8,924 个 ID 全部一致，包含末尾的 151643。
4. [Web 回环请求](web.json)采用 8 个客户端线程、4 个服务端工作者。开关各测 16 条，每模型各 4 段长文、4 个短问。32 次均返回 HTTP 200，无拒绝、过期或截断，两组计算并发峰值均为 4。逐条核对词元数，JSON 向量还原为 float32 后，关闭时与旧版默认值、开启时与移植版 FP32 结果逐字节一致。这里验证了并发正确性，未测 HTTP 吞吐或长期容量。
5. [模型及本地包记录](regression.zip)包含 7 组测试和独立消费程序的日志。Safetensors 在 packed 和 fma 模式下各 8 项通过，与 PyTorch 参考向量的最大分量误差分别为 2.61e-7 和 2.84e-7 以内。packed 内核 3 项、F32 GGUF 模型 49 项、1,024 词元边界 4 项均通过。Qwen3 末行直接计算与完整追踪相同。关闭 FMA 的 parallel 冒烟 27 项通过，auto 模式另跑 1 项折叠投影检查。
6. 独立消费本地 NuGet 包时，每款模型取第 0 轮的同一段 393 词元文档。相对 .NET 11 的移植版记录，开启 FMA 时 .NET 9、10、11 最大误差为 0，.NET 8 最大误差 3.02e-7 以内。.NET 11 显式设置 `FmaMode.Disabled` 并断言实际分派，最大误差 2.42e-7 以内。仅在本机验证这两条样本。

## 工作量和复现

Windows x64、i5-13600KF、.NET 11 Release JIT、关闭分层编译，固定逻辑核 0、2、4、6。通过[现有 C# 驱动](../Program.cs)创建 4 个会话，先用前两个会话各预热 1 次。四个工作者依次领取输入。前 8 个请求提交时刻为零，以后每完成一个请求就记录下一个请求的提交时间，以此模拟 8 个在途请求。每次启动独立进程。32 段共 7,654 个有效词元，100 问共 1,270 个，无截断。每轮以 1226 加轮号打乱输入；相同轮次的顺序一致。正式对照的三个版本轮换起始位置。每轮 P95 取最近秩，再取三轮中位数，峰值工作集取最大值。各组计时顺序执行，未使用整机独占环境。

[原始记录](records.zip)含每个进程的计时、逐请求时间线、核心使用率、版本摘要、向量差异和检索对照。不包含权重、原文或原始向量。以下命令只用 Python 标准库，从存档重算时延和吞吐并复核已记录的精度指标、分词和 HTTP 输出摘要。

```powershell
$r = "benchmarks/Embedding.Cpu/round8"
python -B "$r/results.py"
```

实测使用 Python 3.11+、numpy、psutil、tokenizers、.NET 11 SDK。使用新的 `artifacts/r8` 目录。`EMBED_LAB` 下需有原始模型目录 `models/jevembed-kalm-mini`、`models/jevembed-qwen3-0.6b`，以及[固定清单](../results/corpus.json)中的 doc-en.json、query-en.json、warm-en.json。种子和文本处理沿用[第七轮](../round7/README.md)。不需要 R3 的情况下，直接从已提交的源码复测。

```powershell
$env:EMBED_LAB = "G:/embed-lab"
python -B "$r/measure.py" build base full gqa wide gate
python -B "$r/measure.py" measure base full --tag compare --rounds 3
python -B "$r/measure.py" measure base gqa wide gate --tag split --rounds 1
python -B "$r/measure.py" measure base full --tag default --rounds 1
python -B "$r/results.py" --collect artifacts/r8 --output artifacts/r8-report --without-r3
python -B "$r/measure.py" tokens base full
```

本次在 build 命令中另加 `r3 --snapshot G:/maomi-cpu-1226-embed`，compare 和 tokens 命令都在 full 后加 r3。汇总时把 `--without-r3` 换为 `--history G:/embed-r3`，额外逐条核验历史存档。R3 复测基于隔离副本中对应的 JevEmbed 模型、投影、项目文件、两份新内核和共享 PackedProjection，已对照原 R3 工作树核对源文件。其他输入固定为正式基线。生产库沿用原共享实现，R3 的共享代码只在临时目录内对照。

[HTTP 驱动](web.py)需要已构建的 .NET 11 Release Web 服务，在当前计算机上启动临时回环端口。输入来自 compare 和 default 的第 0 轮。用 [NuGet 消费程序](consumer/Program.cs)验证独立加载时，配置独立的 `NUGET_PACKAGES` 缓存，并将 NuGet 源指向当前代码打出的本地 JevEmbed 包及其依赖。以下命令从仓库根目录执行。

```powershell
python -B "$r/web.py"
dotnet build "$r/consumer" -c Release
foreach ($v in 8,9,10,11) {
    dotnet "$r/consumer/bin/Release/net$v.0/Consumer.dll" "$env:EMBED_LAB/models" artifacts/r8
}
dotnet "$r/consumer/bin/Release/net11.0/Consumer.dll" "$env:EMBED_LAB/models" artifacts/r8 --no-fma
```

[模型回归](../../../tests/Maomi.LLM.JevEmbed.Tests/DocumentTests.cs)还需要冻结的 Safetensors 输入和 PyTorch 向量文件 `base-{id}-doc-w4c8-r0.tsv`、`torch-{id}-doc-t4b1-r0.bin`。GGUF 用例从 `--model-root` 指定的另一目录读取模型和参考数据。测试检查运行中取消、会话复用、CPU 额度和释放后的资源计数。

```powershell
$test = "tests/Maomi.LLM.JevEmbed.Tests/bin/Release/net11.0/Maomi.LLM.JevEmbed.Tests.dll"
$gguf = "G:/models/maomi-bench"
dotnet $test --mode packed --suite kernels
foreach ($mode in "packed","fma") {
    dotnet $test --mode $mode --suite documents --data $env:EMBED_LAB --model-root "$env:EMBED_LAB/models"
}
dotnet $test --mode packed --suite models --model-root $gguf
dotnet $test --mode packed --suite long --case boundary1024 --model-root $gguf
dotnet $test --mode parallel --suite smoke --model-root $gguf
```
