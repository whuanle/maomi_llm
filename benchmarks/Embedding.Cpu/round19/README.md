# JevEmbed 第十九轮 CPU 优化

在 Windows x64、i5-13600KF 上，四个会话同时编码四篇接近 1,024 词元上限的长文，KaLM Mini 的批次耗时降低 10.88%，Qwen3 0.6B 降低 12.56%。两个模型都在三次配对中全部跑得更快。短问没有观察到稳定收益。

## 实际模型

基线为 `fe32c51`。使用 .NET 11 Release，关闭分层编译，固定逻辑处理器 0、2、4、6，四会话，单次请求一条。两版都从相同的 Safetensors 文件加载，允许 FP32 FMA，选择按需打包的 INT8 适配器，沿用默认串行文件校验。未使用映射 INT8 文件。每次启动新进程，以短问预热三次，记录后续整个工作负载的墙钟时间和进程 CPU 时间。文档计时包含首次打包。每组新旧版本交错执行三次，取各自的中位数，负数代表用时减少。

| 模型 | 输入 | 基线，秒 | 本轮，秒 | 耗时变化 | CPU 时间变化 |
|---|---|---:|---:|---:|---:|
| KaLM Mini | 4 篇长文 | 3.4513 | 3.0757 | −10.88% | −9.80% |
| Qwen3 0.6B | 4 篇长文 | 5.7814 | 5.0550 | −12.56% | −13.28% |
| KaLM Mini | 32 段文档 | 5.9077 | 5.6076 | −5.08% | −3.43% |
| Qwen3 0.6B | 32 段文档 | 9.0625 | 9.0244 | −0.42% | −1.82% |
| KaLM Mini | 100 个短问 | 2.9084 | 2.9842 | +2.61% | −0.27% |
| Qwen3 0.6B | 100 个短问 | 3.6133 | 3.6469 | +0.93% | 0.00% |

[长文](longdocs/summary.csv)由 MLQA 段落拼接而成，四篇分别为 988、983、961 和 989 词元，共 3,921 词元，四条同时提交，无截断。48 个向量在新旧版本间逐字节相同，摘要与第十八轮的 INT8 长文结果相符。

[常规测试](summary.csv)最多八条在途。32 段共 7,654 词元，24 段达到 128 词元，只有两段达到 512 词元。两款模型各有两轮耗时下降，三轮 CPU 时间均下降。计入加载和预热后，KaLM 总时间减少 3.71%，Qwen3 增加 0.62%。峰值工作集的中位数分别增加 2.95 MiB、减少 1.07 MiB，受控内存预算不变。

100 个短问共 1,270 词元，单条 6 至 23 词元，均未进入六行 INT8 内核或长文分块。KaLM 的短问 P95 从 278.06 升至 302.10 毫秒，Qwen3 从 342.33 升至 342.92 毫秒。KaLM 三组配对都变慢，其中第三组 P95 增加 84.31%。原始结果见[各轮记录](rounds.csv)和[配对变化](paired.csv)。

为检查短问波动，另对 KaLM 做了[六组复测](queries.csv)。对三种输入顺序各测两遍，第二遍颠倒版本先后。100 问耗时中位数为 2.9130 → 2.9296 秒（+0.57%），P95 为 283.65 → 286.41 毫秒（+0.97%），CPU 时间增加 0.62%。六组中后运行的版本全部更快，两版各胜三组。原来 P95 增加 8.65% 的幅度未稳定复现，仍需留意短问尾延迟。补测的 1,200 个向量均匹配历史参考。

## 改动依据

用[临时插桩](profile_layers.py)单核运行基线，各模型各取 128、262、386、499 词元的四条文档。按 208 次层执行的计时汇总，所有输出都与第十四轮 INT8 参考一致。下表是各模型内部各阶段占层内总时间的比例，包含插桩开销。正式计时使用未插桩的 Release 版本。

| 模型 | Q/K/V | 输出投影 | gate + up | down | GQA | 其他 |
|---|---:|---:|---:|---:|---:|---:|
| KaLM Mini | 13.42% | 10.56% | 42.94% | 17.30% | 12.00% | 3.78% |
| Qwen3 0.6B | 37.41% | 18.64% | 21.18% | 8.13% | 8.91% | 5.74% |

- [INT8 投影](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/JevInt8Projection.cs)把同一组 16 列的权重从供五行复用改为六行。尾组缺行时复用组内第一行的输入地址，只写有效行。输入宽度为 3,072 或 4,864 的下投影达到 512 行后，每次处理 120 行，再遍历当前工作线程负责的列。最大的输入块约 606 KiB。
- [FP32 投影](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/JevEmbedProjection.cs)在宽度 896 或 1,024、至少 512 行、启用 FP32 FMA 且未走宽矩阵内核或融合激活时，以 192 行为一块。若最终多出一行，将其并入前一块，保持原来的三行归约顺序。该路径也可用于纯 FP32 推理，本轮端到端性能数据只覆盖按需 INT8 适配器。
- 分块使用原有输入和输出切片，无新增矩阵缓冲区。量化计算、权重格式、注意力算法和适配器选择保持不变。开发时第一个六行原型读取偏移有误，已排除其数据。修正后重新生成所有正式记录。

[单核微基准](micro.csv)使用固定种子的合成矩阵，绑定逻辑处理器 4，六组交错对照。每种形状每进程预热一次，测三次，取每版 18 个样本的中位数。排除权重打包和结果摘要计算，INT8 包含输入量化。262 和 499 行的 INT8 耗时降低 4.74% 至 8.18%。970 行时，两个 INT8 下投影分别降低 9.09% 和 10.80%，FP32 的 896 × 896 和 1,024 × 2,048 分别降低 26.59% 和 30.10%。18 种形状共 648 次输出均逐位一致。

## 回归

[INT8 测试](../../../tests/Maomi.LLM.JevEmbed.Tests/Int8ProjectionTests.cs)覆盖 1 至 12 行、511/512 和 599 至 601 行、尾部保护区及多线程分列。[FP32 测试](../../../tests/Maomi.LLM.JevEmbed.Tests/WideProjectionTests.cs)覆盖 511/512、575 至 578 和 1,024 行。常规 24 次进程共 1,584 个向量与第十四轮 INT8 参考逐字节一致。

[回归记录](regression.zip)含 JevEmbed 345 项、Runtime 343 项和 CoreOnly 208 项的结果，以及 Web、.NET 8 至 11 本地包和指令集回退检查。映射 INT8 下，39 条检索查询向量摘要与第十四轮相符。[四篇长文和 56 条双语输入](extra.json)的 FP32 和 INT8 各自结果与上轮相符，另有[跨进程共享测试](sharing.json)。向量一致性只针对各自配置的历史输出。本轮未重新评估检索召回率，未测试 Linux、NativeAOT、长期负载或全解决方案。

## 复现

在仓库根目录用 Python 3.11 及以上版本的标准库复核归档，无需模型或原文。

```powershell
$r = "benchmarks/Embedding.Cpu/round19"
python -B -S "$r/verify.py"
```

重跑需要[第十四轮的模型、语料与 Python 依赖](../round14/README.md#回归和复现)、支持 AVX-VNNI 的 CPU 以及 .NET 11 SDK。确认亲和性掩码适用本机。分别从 `fe32c51` 和当前版本的 Release 构建保留 net11.0 的 `Maomi.LLM.Runtime.Embedding.JevEmbed.dll`，将两份文件路径分别赋给 `$base` 和 `$new`，使用新目录。

```powershell
$env:EMBED_LAB = "G:/embed-lab"
$env:DOTNET_TieredCompilation = "0"
$env:DOTNET_PROCESSOR_COUNT = "4"
$env:MAOMI_BENCH_JEV_INT8 = "1"
$work = "artifacts/r19-replay"
$out = "$work/report"
$models = "$env:EMBED_LAB/models"
$driver = "$r/../round14/driver/bin/Release/net11.0"
dotnet build "$r/../round14/driver" -c Release
dotnet build "$r/probe" -c Release
python -B "$r/../round14/measure.py" --prepare --source "$work/inputs"
python -B "$r/../round12/longdocs.py" --base $base --new $new --driver $driver --output "$out/longdocs"
python -B "$r/../round15/compare.py" --run --base $base --new $new --source "$work/inputs" --models $models --work "$work/run"
python -B "$r/../round15/compare.py" --collect --work "$work/run" --output $out
python -B "$r/queries.py" --app "$work/run/app" --source "$work/inputs" --models $models --output $out
$process = Get-Process -Id $PID
$oldMask = $process.ProcessorAffinity
try {
    $process.ProcessorAffinity = 0x10
    python -B "$r/micro.py" --base $base --new $new --output $out
} finally {
    $process.ProcessorAffinity = $oldMask
}
```

若要单独复现基线的分层计时，将本轮 `profile_layers.py` 放到 `fe32c51` 工作树下同一相对路径，在该树根目录运行以下命令，输入路径使用上一步准备的绝对路径。插桩只在临时副本中生效。

```powershell
New-Item -ItemType Directory artifacts -Force | Out-Null
python -B "$r/profile_layers.py" --run --models $models --source $inputs --output artifacts/r19-profile
```
