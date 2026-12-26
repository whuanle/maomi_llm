# BERT 与 MiniLM 的计算路径和回归

## 使用条件

原有 `Load` 和 `Adapter` 保持原路径。`LoadPacked` 是可选快速入口。手工装载要同时选 `PackedAdapter` 和 `CpuKernels.AllowFp32Accumulation = true`。`CpuKernelDispatch.UsesFp32Fma` 还要求 AVX2 和 FMA 实际可用。检查来源权重、角色、指令、分词、归一化、维度和索引元数据后再切换。回滚时换回原适配器，文件内容不变。

[BERT 示例](../../src/Maomi.LLM.Runtime.Embedding.Bert/README.md)使用 `BertBatch`，支持 BGE、E5 和 GTE。[MiniLM 示例](../../src/Maomi.LLM.Runtime.Embedding.MiniLM/README.md)保留原有 `MiniLmBatch`。每批 2–8 条，BERT 和 MiniLM 工作区分别容纳 512 和 256 个词元，计入前缀和特殊词元。各句独立分词和截断。整句不能装下时，先处理已装入的句子，再继续使用同一工作区。位置和注意力均重新起算，文本中的字面量 `[PAD]` 仍是有效内容。严格模式中任何一句超长都使整个任务失败。批次结果按输入顺序复制到独立快照。

BGE 末层先计算全部键和值，随后将各句第一行复制到隐藏状态开头，只投影这些 CLS 行。跟踪隐藏层时保留所有行。E5、GTE 和 MiniLM 保留每句的全部有效位置并独立均值池化。BGE 查询使用原有语言对应指令，E5 的查询、段落分别使用 `query: ` 和 `passage: `。GTE 与 MiniLM 不新增指令。调用方预先渲染文本时应选 Raw。

## 迭代与取舍

1. 传统路径保留映射的 FP32 以及按 4 个输出通道逐块解码的 F16 和 Q8_0。初版常驻面板尝试按 16 个输出通道连续排列，每次计算 6 个输入行。仅改变布局时，部分短请求的收益很小，MiniLM Q8_0 的短文本还可能因 FP32 读流量增加而回退。没有将它设为强制默认。
2. Windows x64 .NET 11 Release 的 `DOTNET_JitDisasm=*PackedProjection:Six` 显示内层循环使用 2 次向量加载、6 次广播、12 次向量 FMA。初版反复计算 32 位跨行偏移并做符号扩展，改用原生宽度偏移，增加 2 行专用尾块，保留 3 行与单行处理。所有尾块按同一顺序累加，句子位置不会改变舍入路径。采用与 Verdict 相同的 8×8 转置办法打包矩阵与键。
3. 只在显式快速路径启用向量化 GELU、残差、LayerNorm 和注意力。GELU 保留 Abramowitz–Stegun 7.1.26 形式，用 7 阶多项式近似区间缩减后的指数。对小于 −87 的负指数输入置零。LayerNorm 仍按双精度求均值和方差。注意力一次最多保留 6 行分数，最后一组键补到 16 的倍数后，对无效列置负无穷，Softmax 后移除无效列再乘 V。投影、注意力、激活分别按输出通道、头、行借用空闲计算名额。
4. 所有矩阵只在首次需要时构造，持有常量与映射租约期间最多一个线程打包，2 毫秒间隔检查等待者取消。写完且通过取消检查后发布只读数组。构造失败可以重试。取消或卸载不会让下一次调用读到半成品。原模型文件保留，额外受控常量预算为 `layers × 12 × hidden² × 4 + 262144` 字节。尾项包括最大 16×2048 转换块和数组元数据。清空引用时机为模型关闭且最后一个租约释放。操作系统工作集和托管垃圾回收另计。

| 模型或容器 | 增量预算 MiB | 两种模式的最大分量绝对差 |
|---|---:|---:|
| BGE 中文 | 48.25 | 4.47e−7 |
| BGE 英文 | 81.25 | 4.60e−7 |
| E5 small v2 | 81.25 | 1.42e−7 |
| GTE small F16 | 81.25 | 5.44e−7 |
| MiniLM Safetensors F32 | 40.75 | 3.20e−7 |
| MiniLM GGUF F32 | 40.75 | 3.20e−7 |
| MiniLM GGUF F16 | 40.75 | 2.68e−7 |
| MiniLM GGUF Q8_0 | 40.75 | 2.87e−7 |

表格来自[双会话小样本](profile/real-2.csv)，用于值域回归。各行在相同源精度下对照，以 8 个短输入和一个超长输入为样本。同精度默认和快速路径的余弦要求 ≥0.999999，分量绝对差 ≤5e−5，平方范数偏差 <1e−5。默认、快速两种模式各自的单句与批量结果都逐值相等，含空字符串、字面量 [PAD]、重复请求、跨工作区拆分以及输入数组修改。BGE 的完整隐藏层观察与 CLS 优化结果一致。每轮两会话共享模型，释放后受控预留清零，历史快照可读。冷启动时设置 4 ms 取消，`cancelled` 表示实际触发。三种 GGUF 的本次定时取消没有先于完成事件，不能据此声称覆盖所有精度的构造中断。

## 复测

从仓库根目录执行。先按主基准说明准备模型和 MLQA 开发集。单核检查固定逻辑处理器 8。双会话检查在该核上分时运行两个工作线程，用于检查并发语义。CSV 中的耗时含线程轮转和干扰，不用来推算产能。

```powershell
$env:DOTNET_TieredCompilation = '0'
$env:DOTNET_PROCESSOR_COUNT = '1'
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x100
$project = 'tests/Maomi.LLM.Embedding.Packed.Tests'
$models = 'G:/models/maomi-bench'
$mini = 'F:/workspace/maomi_llm/artifacts/models/embedding/model.safetensors'
dotnet build $project -m:1 -c Release -p:UseSharedCompilation=false
$dll = "$project/bin/Release/net11.0/Maomi.LLM.Embedding.Packed.Tests.dll"
dotnet $dll
foreach ($mode in 'no-fma','strict','scalar') {
    dotnet $dll $models $mini bge-small-zh 1 $mode
}
$env:DOTNET_PROCESSOR_COUNT = '2'
dotnet $dll $models $mini '' 2
```

[数学夹具](../../tests/Maomi.LLM.Embedding.Packed.Tests/MathChecks.cs)对 1 到 13 行、8 个宽度、未对齐输入和 37 列步幅做 26,936 次检查，含未触碰的尾列。输出与按顺序使用 `MathF.FusedMultiplyAdd` 的标量对照逐值相等。65,536 点上 GELU 相对原标量近似的最大差为 4.77e−7，负指数与 `MathF.Exp` 的最大差为 5.96e−8。BGE 中文在[关闭 FMA](profile/real-no-fma.csv)、[关闭快速累加](profile/real-strict.csv)以及[纯标量](profile/real-scalar.csv)下，新旧适配器逐值相等。两包 net8.0 到 net11.0 Release 编译通过。

独立插桩见[分阶段数据](profile/README.md)。正式吞吐、召回和索引结论以完整矩阵为准。

## .NET 11 Native AOT

[native.ps1](profile/native.ps1)分别构建 `win-x64` AVX2 与默认指令集版本。每种构建独立存放在 `artifacts/bert-native`，编译器响应文件中的 `--parallelism:1` 和进程掩码 `0x100` 同时限制编译资源。脚本只在本机生成二进制，未创建 NuGet 包。

```powershell
& ./benchmarks/Embedding.Cpu/profile/native.ps1 -Models 'G:/models/maomi-bench' -Mini 'F:/workspace/maomi_llm/artifacts/models/embedding/model.safetensors'
```

AVX2 版本在本机通过 `RuntimeFeature.IsDynamicCodeSupported == false` 和 `UsesFp32Fma == true` 两项检查，前者在所有用例检查，后者只在显式开启快速路径时检查。8 种源配置各执行两种适配器，最大差 5.44e−7，批内与单句完全一致。[AVX2 模型记录](profile/aot-avx2.csv)、[独立计算检查](profile/aot-avx2-math.txt)与[程序 SHA-256](profile/aot-avx2.sha256)可分别核对。指定 AVX2 发布需要目标处理器支持对应 ISA。

[六行投影反汇编](profile/six.asm.txt)来自 JIT 优化构建。用 `DOTNET_TieredCompilation=0`、`DOTNET_JitDisasm=*PackedProjection:Six` 和 `DOTNET_JitStdOutFile` 可单独复核寄存器和循环。采样应独立于延迟测试。

默认指令集的 [win-x64 Native AOT 版本](profile/aot-portable.csv)未向程序提供 AVX2/FMA，8 种源配置的原始适配器和快速适配器均通过真实输入回归，二者输出逐值相等。[单独 SIMD 夹具](profile/aot-portable-math.txt)按运行时检查结果跳过。此处的“不可用”描述该二进制暴露的指令能力，同一处理器上的 AVX2 专用构建可以使用硬件加速。[默认构建 SHA-256](profile/aot-portable.sha256)与 AVX2 构建分开保留。

## 打包中断和并发重试

在工作树根目录执行 `python benchmarks/Embedding.Cpu/profile/race.py`。模型目录来自 `EMBED_LAB/models`，默认 `G:/embed-lab/models`。该[辅助脚本](profile/race.py)将两个模型包拷贝至临时项目，在第一块 16 通道面板写完但矩阵尚未发布时阻塞构造者。另一个会话等待同一矩阵，进入锁等待分支后才允许测试继续。[驱动程序](profile/Race.cs.in)分两种情形取消构造者或等待者。前者要求另一个会话可接手重建，后者要求等待者能在持锁者继续运行前退出。两个会话随后复用已发布的只读面板。

[16 组确定性检查](profile/race.csv)覆盖 8 种实际权重格式，每种分别取消两个位置。只有目标任务取消，另一个任务成功，取消方在同一会话重试后与成功方向量逐值一致。关闭后受控预留字节数全部为 0。这里是显式插入同步点的行为测试，正式计时中没有这些阻塞点。
