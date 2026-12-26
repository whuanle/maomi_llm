# JevEmbed 第九轮，长文投影分块

本轮从[第八轮](../round8/README.md) `d5ecd34` 出发，以 `251974c` 作为分模型取舍的候选。最终代码 `80e1860` 只为 Qwen3 的注意力输出和门投影增加 [6 行 × 16 列分块](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/JevWideProjection.cs)。KaLM 保留原计算路径。两款模型仍未达到 32 段 10 秒目标。

## 正式对照

在 Windows x64、i5-13600KF、.NET 11 Release 上固定逻辑核 0、2、4、6，关闭分层编译。新旧两版都开启 FP32 累加，每次在独立进程加载原始 Safetensors，预热两句后计时。沿用[同一驱动](../Program.cs)，4 个会话模拟 8 个在途请求，每轮用相同顺序对比两个版本，三轮轮换先后。32 段英文文档共 7,654 个词元，100 个短问共 1,270 个词元，无截断。建库耗时包括分词、模型计算和归一化，未含模型加载、预热、落盘和索引构建。P95 取每轮最近秩后再取三轮中位数，含模拟排队。

| 模型 | 版本 | 建库秒数 | 词元/秒 | CPU 秒 | 峰值 MiB | 文档 P95 毫秒 | 短问 P95 毫秒 |
|---|---|---:|---:|---:|---:|---:|---:|
| KaLM | 基线，保留 | 11.2146 | 682.50 | 43.016 | 1543.41 | 4157.423 | 280.859 |
| KaLM | 候选，未采用 | 11.1277 | 687.83 | 42.734 | 1541.65 | 3923.105 | 296.064 |
| Qwen3 | 基线 | 14.0980 | 542.91 | 53.953 | 1900.77 | 5197.224 | 356.807 |
| Qwen3 | 候选，采用 | 13.4671 | 568.35 | 52.062 | 1899.84 | 4977.098 | 346.514 |

表中 CPU 秒和最大工作集使用建库进程数据。详见[三轮汇总](summary.csv)、[配对差异](paired.csv)、[逐进程记录](rounds.csv)和[原始时间线及质量摘要](records.zip)。独立进程顺序执行，主机有其他负载。其他程序的负载、频率和缓存会影响绝对用时，因此按同期结果比较。

- **Qwen3** 三轮建库耗时分别减少 1.91%、4.48%、4.10%。两组中位数相比减少 4.48%，CPU 时间减少 3.50%，文档 P95 降低 4.24%。短问 P95 降低 2.88%。
- **KaLM** 三轮建库耗时分别减少 4.31%、0.78%、1.08%。中位数只改善 0.78%，短问 P95 上升 5.41%，超过 5% 的限制。最终包保留原 KaLM 路径。
- **短问复测** 6–23 个词元的短问未触发新内核，受调度和频率影响。Qwen3 单独逆转执行顺序[复测三轮](repeat.zip)，短问 P95 从 349.661 毫秒变为 350.825 毫秒，增加 0.33%。第三轮候选达到 422.373 毫秒。600 个输出与主对照逐字节相同。不据此承诺短问提速。

## 选型依据

先取第 0 轮前 12 段，用带计时的独立程序集对每层 11 个阶段采样。基线的七个投影相关阶段合计占 KaLM 的 94.37%、Qwen3 的 91.86%。Qwen3 的注意力阶段占 5.16%，输出投影阶段占 15.73%。修正版输出投影阶段占 11.66%。输出投影阶段也包括残差和下一次归一化，下投影包括残差，上投影包括 SiLU。占比是各会话阶段墙钟计数之和的比例，含线程等待，不等于纯算子 CPU 时间。优化后采样与构建并行，仅用于观察阶段分布。详见[阶段占比](stages.csv)和[每层计数与筛选记录](screen.zip)。

四种候选各在未插入计时代码的进程上单测一次。单次筛选样本较小，正式收益使用上表三轮数据。

| 12 段用时，秒 | 基线 | trial | fold | inner | shortblock |
|---|---:|---:|---:|---:|---:|
| KaLM | 4.6450 | 4.4776 | 4.7723 | 4.5838 | 4.5702 |
| Qwen3 | 5.7558 | 5.4882 | 5.6778 | 5.5628 | 5.5355 |

- **trial** 复用已有 512 × 16 的局部权重块。按输入维顺序累加，每次至多处理六行，在至少 128 行的 Q、K、V、输出投影、门投影和下投影中启用。工作线程栈上权重块至多 32 KiB，另有至多 60 字节对齐空间。无新增持久权重或会话工作区。这是通过小样本筛选的首版。
- **fold** 另将上投影按每 192 行、16 列分块写入临时缓冲区，再逐行计算带门控的 SiLU，需要额外 12 KiB。**inner** 在 fold 上交换输入块与输出列组的循环顺序。**shortblock** 在 fold 上将输入块缩短至 256。三个方案只保留为[实验补丁](fold.patch)和[构建脚本](run9.py)。
- **full** 为三轮对照使用的修正版候选。在 trial 的基础上，Qwen3 保持原有 Q、K、V 规约。输入宽度为 1,024 时，只有输出为 3,072 列的门投影会新启用分块。按投影完整形状分派，工作者只负责指定列片。候选还对 KaLM 的 896 宽度启用分块，测完后将这一项撤回。
- [运行库分派](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/JevEmbedProjection.cs)保留上投影和 Qwen3 末层的原有累加顺序，确保追踪所有位置与仅计算最后一个位置得到相同输出。使用 AVX2、FMA 且设置 `EngineOptions.CpuKernels.AllowFp32Accumulation = true` 才进入本路径。[Web](../../../src/Maomi.LLM.Web/README.md) 的服务级选项 `MAOMI_EMBEDDING_PACKED=1` 对其他嵌入模型也生效，默认值仍为 0。

## 1,024 词元边界

首版在 Qwen3 长文上未过关。原有[冻结参考](../../../tests/Maomi.LLM.JevEmbed.Tests/ModelTests.cs)要求末层隐藏状态最大绝对误差不高于 0.001。下表摘自[边界检查记录](boundary.txt)。某项超限时测试会停止该用例，不继续比较第二份参考。

| Qwen3 相对基线增加的分块范围 | 常规参考误差 | 官方 SDPA 参考误差 | 结果 |
|---|---:|---:|---|
| Q、K、V、输出、门投影 | 0.001701 | 未执行 | 淘汰 |
| 仅输出投影 | 0.001036 | 未执行 | 淘汰 |
| 输出和门投影 | 0.000764 | 0.000849 | 通过 |

首版在 32 段上的 Top-10 一致仍不足以覆盖长上下文的误差。按原标准选定修正版后，重新执行三轮完整对照。上表只描述本机冻结样本，不代表任意 1,024 词元输入的误差上界。

## 正确性

1. 两款模型三轮共 792 条候选向量，包含重复输入。低于 128 词元的 648 条与基线逐字节一致，达到阈值的 144 条因规约顺序变化存在差异。最大分量绝对误差低于 3.40e-7，最小余弦超过 0.999999999995。按 FP64 精确余弦对 32 段排序，100 问在五种新旧向量组合中均保持原 Top-10 顺序，包括交替替换半数文档。未测近似索引、标注召回率或大规模语料。
2. [关闭 FP32 的候选结果](default.json)与第八轮默认路径 264 条向量逐字节一致。[最终包校验](selected.json)从本地包提取 .NET 11 程序集，开启 FP32 重放第 0 轮。KaLM 与基线、Qwen3 与候选的文档和短问共 264 条逐字节相同，词元与维度一致。[Web 回环验证](web.json)用最终构建和 8 个客户端线程，开关各测 16 次。32 次请求均成功，无拒绝、过期和截断，计算并发峰值为 4。还原后的 float32 向量与对应参考一致。该组只检查正确性。
3. [最终回归](regression.zip)中，packed 内核 3 项、Safetensors 两种计算设置各 8 项、GGUF 49 项、1,024 词元边界 4 项、关闭 FMA 的 parallel 冒烟 27 项及自动模式内核 1 项全部通过。Qwen3 边界测试中，完整追踪和仅计算最后一行的输出相同。独立 NuGet 消费程序在 .NET 8、9、10、11 各验证一段 393 词元文本和两款模型，.NET 11 另测显式禁用 FMA。该程序以取舍前的候选为误差参考，最大分量绝对误差低于 5.04e-7。

## 复现

在仓库根目录，使用 Python 3.11 或更高版本。以下命令仅依赖标准库，检查归档与统计结果。

```powershell
$r = "benchmarks/Embedding.Cpu/round9"
python -B "$r/audit.py"
python -B "$r/stages.py"
python -B "$r/repeat.py"
python -B "$r/compat.py" --verify
python -B "$r/selected.py"
```

重新测量需要 .NET 11 SDK、numpy、psutil、tokenizers，模型和输入目录同[第八轮](../round8/README.md)。使用空的 `artifacts/r9` 和新的报告目录，基线和候选从 Git 读取。脚本会拒绝覆盖原有归档。实测用独立副本，已核对两版源码文本。Git 换行符转换可能导致文件摘要不同。

```powershell
$env:EMBED_LAB = "G:/embed-lab"
python -B "$r/run9.py" build base prof trial fold inner shortblock full profnew
python -B "$r/run9.py" sample prof base trial fold inner shortblock
python -B "$r/run9.py" measure base full
python -B "$r/audit.py" --collect artifacts/r9 --output artifacts/r9-archive
python -B "$r/run9.py" sample profnew
python -B "$r/stages.py" --collect artifacts/r9 --output artifacts/r9-archive
python -B "$r/repeat.py" --collect --output artifacts/r9-archive
python -B "$r/compat.py"
python -B "$r/selected.py" --package artifacts/sixth-final/feed/Maomi.LLM.Runtime.Embedding.JevEmbed.0.1.5.nupkg
```

[默认向量与 HTTP 核验](compat.py)还需要已在最终代码构建的 .NET 11 Release Web 服务。[包验证](selected.py)的参数替换为从最终代码打出的本地包。实测默认路径另选逻辑核 8、10、12、14，不将其时间纳入性能对照。
