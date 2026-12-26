# JevEmbed 第十一轮，长文投影内联

**保留第十轮运行时。** 初版在 KaLM Mini 有收益，但 Qwen3 每轮都更慢。只为 KaLM 长文增加专用循环后，KaLM 也连续三轮变慢，短问 P95 增幅超过 5% 上限。两款模型仍未达到 32 段 10 秒的目标。原有短问合批设置不变。

## 收窄版与同期基线

| 模型 | 基线 32 段 | 收窄版 32 段 | 耗时变化 | CPU 时间变化 | 短问 P95 毫秒 | P95 变化 |
|---|---:|---:|---:|---:|---:|---:|
| KaLM Mini | 11.4591 秒 | 11.7123 秒 | +2.21% | +2.32% | 297.72 → 318.88 | +7.11% |
| Qwen3 0.6B | 14.4339 秒 | 14.7092 秒 | +1.91% | +1.81% | 414.31 → 434.95 | +4.98% |

收窄版的 [单线程投影](projections.csv) 中，KaLM 256 行门投影快 3.03%，折叠上投影慢 4.03%。同一组中未走专用循环的 12 行投影也出现数个百分点的波动。主机负载和频率可能影响这些小幅差异。没有足够证据表明这种循环改动能稳定缩短长文建库时间。后续应先定位内存带宽与缓存缺失，再考虑调整权重布局。

详见[汇总](summary.csv)、[逐次用时](rounds.csv)、[每轮配对](paired.csv)、[原始时序与向量摘要](records.zip)及[投影测量](projections.zip)。

## 测量范围

基线为[第十轮](../round10/README.md) `d6cf0bc` 最终本地包的 .NET 11 程序集。Windows x64、i5-13600KF、Release、关闭分层编译，使用 AVX2/FMA 和 FP32 累加。按实验分别进行三轮同期对照，每轮轮换先后顺序。两次实验期间主机有其他负载，不能直接跨实验比较耗时。

- 每个进程在逻辑核 0、2、4、6 加载一款原始 Safetensors。4 个会话维持最多 8 个在途请求。使用两条样本做三次预热，顺序为第一条、第二条、第一条。正式请求使用单条 `Run`，没有启用上轮的合批。
- 每轮 32 段英文文档共 7,654 个词元或 100 个短问共 1,270 个词元。计时含分词、推理和向量输出，排除加载、预热、落盘和索引构建。P95 按模拟提交至完成取最近秩。表中变化通过同一指标的两个三轮中位数相除得到，配对变化则在同一轮内相除。
- 逐条校验输入键、维度、词元数、无截断、向量 FP32 字节摘要和 8 个在途请求的补入时序。向量基准仍为[第九轮质量归档](../round9/records.zip)中 KaLM 的 `refSha256` 与 Qwen3 的 `sha256`。

## 14 个候选的筛选

先用第 0 轮的前 12 段做一次筛选。每个配置、每款模型均在独立进程运行。单轮筛选用来选择待复测的改动，不能代替三轮完整对照。[用时和进程 CPU 时间](screen.csv)以及[逐条时序和摘要](screen.zip)覆盖基线与 14 个候选，共 360 条输出。

| 代号 | 改动 |
|---|---|
| base | 第十轮最终包 |
| inner | 宽投影先遍历输入块，再遍历输出列 |
| rows | 未使用宽投影的 FP32 长输入每 48 行调用一次投影 |
| innerrows | 合并上面两项 |
| block | 把宽投影输入块从 512 缩到 256 |
| tail | 用按有效行数判断的六行内核处理尾行 |
| unroll | 宽投影每次展开两个输入维度 |
| ptr | 预先建立六个输入行引用，循环中按下标访问 |
| const | 按五个固定输入宽度分别编译六行内核 |
| inline | 请求内联宽投影的六行内核 |
| panel | 请求内联每次处理四个输出列的 `JevPanel.Tile<T>` |
| panelinline | 同时请求内联两种投影 |
| ptrinline | 行引用与六行内联组合 |
| panellong | 在 panel 基础上将长输入的完整三行循环单独提取 |
| panellongfixed | 为提取的循环增加 896、1,024 两个固定宽度版本 |

panel 在 KaLM 筛选中使用 17.23 CPU 秒，是 15 个配置中最低的。Qwen3 为 21.23 CPU 秒，略高于基线 21.08。选择它做完整对照，验证共享内核是否值得变更。其余临时变体仅保留测量记录。

## 投影与机器码

KaLM 的门投影和折叠上投影、Qwen3 的 Q 投影和折叠上投影都经过 [JevPanel](../../../src/ModelKernels/JevPanel.cs)。每个面板连续计算四列，完整块同时计算三行。每个输入行有四个向量累加器。原来的三行方法在本机 Windows x64 的 .NET 11 Release JIT 上，进出一次需保存和恢复 XMM6 至 XMM15。对 `Tile<T>` 标记 `AggressiveInlining` 后，JIT 将三行计算与一、两行的余数处理放进调用方，减少重复的寄存器保存与恢复。内联只是提示，其他 JIT 或 CPU 不保证产生相同代码。没有调整浮点规约、投影阈值或并发额度。

### 初版与范围收窄

初版只在 JevEmbed 编译时设置内联提示。按三轮中位数比较，[初版整机结果](initial/summary.csv)如下。

| 模型 | 基线 32 段 | 初版 32 段 | 耗时变化 | CPU 时间变化 | 短问 P95 变化 |
|---|---:|---:|---:|---:|---:|
| KaLM Mini | 11.9263 秒 | 11.3425 秒 | −4.89% | −1.85% | +1.66% |
| Qwen3 0.6B | 13.9835 秒 | 14.1024 秒 | +0.85% | +2.17% | −4.15% |

KaLM 三次配对分别缩短 0.16%、5.77% 和 3.17%。Qwen3 三次均慢于同期基线。短问 P95 在其中一次 Qwen3 基线达到 729.40 毫秒，其他两轮分别约 395 和 369 毫秒。保留这个异常值，没有剔除测量。详见[逐次用时](initial/rounds.csv)、[配对变化](initial/paired.csv)、[原始记录](initial/records.zip)。

为核对单个投影，使用单线程 [C# 探针](probe/Program.cs)，固定逻辑核 4，测量 8 个形状。按基线、候选、候选、基线的顺序重复两遍。每个进程先对每个形状预热两次，根据第二次耗时确定迭代数。表中数值先取进程内 5 轮每次调用用时的中位数，再取同版本 4 进程的中位数。恢复门控输入和结果校验在计时外完成。每种形状的所有进程均检查输出摘要。[初版微基准](initial/projections.csv)中，KaLM 256 行门投影增加 0.04%，折叠上投影减少 1.25%。这些变化小于端到端差异，不能把 4.89% 都归因于内联。

第二版只在 KaLM 输入宽度为 896、至少 128 行且使用 FP32 FMA 时，把三行点积放入专门的行循环。原来每三行一次的寄存器保存与恢复改为每个四列面板一次。尾行仍单独处理。其余形状沿用原点积算法，调用包装有变化，仍需整机复测。三个引用相同源码的翻译项目均未定义 JevEmbed 专用编译符号。

## 正确性与恢复检查

- 30 次筛选加两次各 24 个进程的正式对照，合计 3,528 条输出，包含重复测量。所有结果与选定向量逐字节一致。两次微基准分别对 8 个形状检查摘要，不计入向量总数。
- [新增测试](../../../tests/Maomi.LLM.JevEmbed.Tests/WideProjectionTests.cs)覆盖 896 宽度下 127 至 130 行的四列写入、非连续行跨度、预取消、边界哨兵，两款模型的实际折叠上投影，以及 2,048 和 4,864 宽度的六行分块尾部。基线与两版候选各通过 packed 内核 3 项，基线另通过 parallel 和 auto 各 1 项。[内核回归记录](kernels.zip)保留三个实测程序集对应的报告。
- 运行时源码已恢复至 `d6cf0bc`。恢复后 .NET 8–11 Release 构建零警告、零错误，.NET 11 packed 内核 3 项再次通过。重新构建的 DLL 与上一轮本地包的文件摘要不同，内嵌版本号中的提交从 `a46c5b5` 变为 `d6cf0bc`。复核了 344 个有方法体的方法的 IL 字节流，以及 348 个方法定义的属性与实现标记，未发现差异。初版的内联提示和第二版的专用方法均未保留。
- 本轮不涉及运行时发布，未重复 Web、全解决方案、Linux 或 NativeAOT 验证。

## 复核方法

在仓库根目录用 Python 3.11 或更高版本离线复算。校验脚本只用标准库并复用第九轮向量摘要与第十轮校验逻辑。

```powershell
$r = "benchmarks/Embedding.Cpu/round11"
python -B "$r/verify.py"
```

要重新计时，先从基线 `d6cf0bc` 和本轮候选分别生成 .NET 11 Release 的 JevEmbed DLL，保存在不同目录。用 `$base` 和 `$new` 指向这两个 DLL 文件。[实验补丁包](candidates.zip)内的 `initial.patch` 和 `narrow.patch` 分别应用于未修改的 `d6cf0bc`。包中 `assemblies.json` 记录了实测的三个程序集 SHA-256。使用[上轮的语料、模型和 Python 环境](../round10/README.md)，要求 `artifacts/r11/measure` 与输出报告目录不存在。完整回放使用同一个[驱动](../round10/driver/Program.cs)，仅切换程序集。驱动固定逻辑核掩码 `55`，在其他硬件上应检查拓扑。单线程投影复测时用独立的基准目录保存输出，避免覆盖已归档记录。

```powershell
$env:EMBED_LAB = "G:/embed-lab"
dotnet build benchmarks/Embedding.Cpu/round10/driver -c Release
dotnet build "$r/probe" -c Release
python -B "$r/compare.py" --base $base --new $new
python -B "$r/results.py" --collect artifacts/r11/measure --output artifacts/r11-report
$proc = Get-Process -Id $PID
$oldMask = $proc.ProcessorAffinity
try {
    $proc.ProcessorAffinity = 0x10
    python -B "$r/projections.py" --base $base --new $new --output artifacts/r11-probe
} finally {
    $proc.ProcessorAffinity = $oldMask
}
```
