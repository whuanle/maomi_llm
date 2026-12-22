# 按模型和量化版本优化 CPU 推理

准备优化一个新模块时，先选定一份权重和一个真实调用入口。例如，JevOS v4 Q4_K_M 在四个固定性能核上执行一次二元判断，目标是在相同题单上降低 P50 和 P95，同时检查每道题的判定与概率。把这几个条件写进实验记录，后续每次只改变一个因素，就能判断收益来自调度、数据布局还是计算精度。

## 1. 让模型包掌握计算路径

按模型版本和权重格式确定包的边界。把权重验证、矩阵尺寸、量化块读取、指令选择、分片阈值和工作区布局放进对应的模型包。由 `Maomi.LLM.Runtime` 管理模型借用、会话、任务取消、内存预算和 CPU 并发许可。相关约束见[模型包架构](model-package-architecture.md)。

| 已验证的权重 | 包内入口或实现 | 独立优化的依据 |
|---|---|---|
| JevOS v4 Q8_0 | [JevOS](../src/Maomi.LLM.Runtime.Jev.JevOS/JevOsProjection.cs) | Q8 解码、长序列分块与注意力布局 |
| JevOS v4 Q4_K_M | [JevOS.Q4](../src/Maomi.LLM.Runtime.Jev.JevOS.Q4/JevOsModel.cs) | 混合 Q4_K 与 Q6_K 张量，部分投影可选 INT8 激活 |
| JevOS v5 Q8_0 | [JevOS.V5](../src/Maomi.LLM.Runtime.Jev.JevOS.V5/JevOsProfile.cs) | 单独校验权重和模型元数据，独立调整执行计划 |
| Verdict Small | [VerdictSmall](../src/Maomi.LLM.Runtime.Decision.VerdictSmall/VerdictProjection.cs) | 384、1536 宽投影和 12 头注意力 |
| Watt Flash 0.1 | [WattFlash](../src/Maomi.LLM.Runtime.Decision.WattFlash/WattProjection.cs) | 分段注意力、6 个头和特定投影尺寸 |

加载时确认权重身份、张量类型、形状和分词规则，创建会话时结合硬件能力与调用方配置选择执行路径。让内层循环直接处理已验证的布局。Q4 和 Q8 可以各自保留相似的实现，避免一个包调整分块或精度时改变另一个包的输出。

拆包前搜索其他项目的 `ProjectReference`、`Compile Include` 和模型 ID。翻译包曾直接编译 JevOS 的量化源码，拆分时把相关计算移入[翻译实现](../src/Maomi.LLM.Runtime.Translation/TranslationQuant.cs)。同时检查解决方案、[打包清单](../tools/pack-runtime-modules.ps1)、CLI、Web、基准和独立 NuGet 消费者。用每份权重逐个验证正确入口能加载，错误入口能拒绝。

## 2. 冻结一组能暴露瓶颈的输入

决策模型用 [JevBench 和 BoolQ 的 100 题方案](../benchmarks/Maomi.LLM.Decision.Latency/COMMUNITY-100.md)。两个来源各取 50 题，按完整提示分成五个长度组，每组 20 道互不重复的问题，正负各半。预热使用另外三题。固定数据版本和随机种子，每轮重新打乱顺序，所有实现沿用同一轮的排列，各跑三轮。记录题号、轮次、真实标签、输入长度、输出和耗时。

迁移到其他模块时，按决定计算量的维度分组。下表给出可用的第一轮实验设计。

| 模块 | 怎样分组 | 性能记录 | 正确性对照 |
|---|---|---|---|
| Embedding | 实际 token 数、批大小、批内长短差 | 分词、编码、池化耗时和每秒向量数 | 向量误差、余弦相似度、固定检索集的 Recall@K |
| 翻译 | 语言对、源句长度、实际生成长度 | 首 token 延迟、编码耗时、逐步解码耗时、峰值工作区 | 固定解码参数，核对生成序列、终止条件和译文质量 |
| OCR | 分辨率、长宽比、文字框数、识别行宽 | 解码、预处理、检测、识别和整页延迟 | 相同图像输入，核对框匹配率、漏检和字符错误率 |
| 目标检测 | 输入尺寸、目标密度、候选框数量 | 缩放、主干网络、后处理和整帧 P95 | 固定置信度和 NMS 阈值，核对框坐标、类别和 mAP |

在常见输入之外，补充刚好跨过分片阈值、向量尾部、最大长度和批次边界的样本。单独留一组未参与选阈值的样本验证泛化。分别测量带缓存和无缓存请求。

## 3. 用三组对照定位性能差距

1. **测默认入口。** 按调用方实际使用的 `Load`、线程设置和 JIT 运行，分别记录加载、首次请求和预热后的请求。保留改动前的代码版本与结果。
2. **固定执行环境。** 在同一台机器上测单核、固定多核和默认调度。记录 CPU 型号、逻辑核编号、指令集、线程数、运行时和编译选项。锁定相同核数后再比较内核。单请求和多请求并发分开测量。
3. **对齐外部实现。** 对 GGUF 使用相同权重和 token ID，对 Safetensors 使用相同权重、分词器和候选布局。记录对方计时范围。这里 Maomi 包含分词和调度，llama.cpp 使用服务端 `prompt_ms`，并校验提示缓存命中数为零。Verdict 和 Watt 对照上游 PyTorch CPU。复用历史数据时标出测量轮次。当前 JevOS 基准在计时前计算 GGUF 的 SHA-256，比较前校验双方的摘要。

按题号和轮次配对。计算全部请求的 P50、P95、总耗时、各长度组分位数和逐题胜次。延迟降幅为 `1 − 新耗时 / 基线耗时`。同时记录进程 CPU 时间、墙钟时间、分配量、峰值工作区和常驻权重副本。若结果接近进程间波动，交换运行顺序并用新进程复测。

## 4. 从热点决定改哪一层

先在独立的诊断构建里按阶段计时。并行任务记录各线程计算时间之和与请求墙钟时间，分别计算占比。正式基准关闭插桩。每次实验保留输入与输出，便于找出加速和回退出现在哪个长度组。

- **投影乘加占主导。** JevOS Q4 的 30 题剖析中，多行乘加约占进程 CPU 时间的 84.60%，权重解码约占 3.72%。即使完全省去解码，可直接节省的 CPU 时间也只有约 3.72%。这次优先改变投影的数据布局和点积方式。
- **并行度不足。** [Verdict](../src/Maomi.LLM.Runtime.Decision.VerdictSmall/VerdictAttentionWorkers.cs) 把 12 个头分给 2 至 4 个工作线程，每个线程独占一段临时缓冲区。平均核心占用从 1.34 提升至 3.52。短输入要单独验证调度开销。
- **工作分配不均。** [Watt](../src/Maomi.LLM.Runtime.Decision.WattFlash/WattAttentionWorkers.cs) 在四核且输入达到 128 tokens 时拆分部分头的查询行，保留查询可见的完整键和值。测试分别核对每个分片的写入范围和合并后的数值。
- **搬运和中间结果过多。** 画出每个缓冲区的最后一次读取和第一次覆盖。确认无后续读者后再原地打包或融合算子。按实际并发数核算工作区，检查取消后的复用和释放。

[长输入实测](../benchmarks/Maomi.LLM.Decision.Latency/COMMUNITY-100-TUNED.md)记录了这些优化的分组结果。拆包后另做了一轮[等价性复测](../benchmarks/Maomi.LLM.Decision.Latency/COMMUNITY-100-SPLIT.md)，逐条核对了 1,500 次请求的 token 数和概率。这样可以区分代码迁移与数值策略变化带来的影响。

## 5. 近似计算要同时验证速度和决策

以 JevOS v4 Q4_K_M 为例。权重文件沿用同一份 GGUF，显式入口 `LoadWithInt8Activations` 改变了中间激活的表示。需要 .NET 10 或更高版本、AVX2、FMA 和 AVX-VNNI。普通 `Load` 使用浮点激活。

1. [权重打包](../src/Maomi.LLM.Runtime.Jev.JevOS.Q4/JevOsQ4Packing.cs)按八列重排 Q4_K 编码。[激活量化](../src/Maomi.LLM.Runtime.Jev.JevOS.Q4/JevOsActivations.cs)按 32 个通道保存有符号字节、缩放系数和重建值之和。
2. 设 `q`、`a` 为权重和激活的整数编码，`d`、`s` 为各自的缩放系数，`m` 为权重偏移。若一组权重近似为 `d × q − m`，激活近似为 `s × a`，点积应为 `d × s × Σ(q × a) − m × s × Σa`。偏移修正也使用量化后重建的激活总和。混用原始激活之和会引入额外误差。
3. [整数投影](../src/Maomi.LLM.Runtime.Jev.JevOS.Q4/JevOsInt8Projection.cs)每次计算 3 行 × 16 列。前 16 层的部分投影使用该路径，K/V、Q6_K、最后一层和分类头保留原有计算。分层启用后逐次核对 logits、概率和任务输出。
4. 原始 INT8 在 161 条独立参考中有一条跨过 0.5。对 Yes 概率落在闭区间 `[0.475, 0.525]` 的条目，从完整提示用原精度重算，批次中仅重算命中的条目。该样本由 0.496048 恢复到 0.503858，参考值为 0.503856。这个经验区间来自本次观测，区间外仍可能翻转。其他任务要根据自己的输出定义和独立样本重新校准。

在 [Q4 实测](../benchmarks/Maomi.LLM.Decision.Latency/COMMUNITY-100-Q4-INT8.md)中，四核 P50 从 268.58 ms 降到 167.48 ms。三方 100 题判定一致，按真实标签各答对 88 题。INT8 相对默认的最大概率绝对差为 0.016477。每轮触发重算的同一道题，P50 从 75.46 ms 升至 123.61 ms。部署前还要测量实际流量中的临界样本比例，并把重算纳入总耗时。

## 6. 复算一次，再迁移到其他模块

以下示例直接读取仓库的[逐题记录](../benchmarks/Maomi.LLM.Decision.Latency/community-100-q4-int8.csv)。在仓库根目录用 Python 3 运行即可，复算过程只需要标准库。

```python
import csv
from math import ceil
from statistics import median

path = "benchmarks/Maomi.LLM.Decision.Latency/community-100-q4-int8.csv"
with open(path, encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))

ids = {row["id"] for row in rows}
pairs = {(row["id"], int(row["round"])) for row in rows}
assert len(ids) == 100 and len(rows) == 300
assert pairs == {(case, turn) for case in ids for turn in range(3)}

for engine in ("default", "int8", "llama"):
    times = sorted(float(row[engine + "_ms"]) for row in rows)
    p95 = times[ceil(0.95 * len(times)) - 1]
    correct = sum(
        (float(row[engine + "_yes"]) >= 0.5) == (row["truth"] == "True")
        for row in rows if row["round"] == "0"
    )
    print(engine, round(median(times), 2), round(p95, 2), correct)

print("replays", sum(row["replay"] == "True" for row in rows))
```

输出依次是实现、P50 毫秒、P95 毫秒和第一轮答对数。最后一行是三轮重算总次数。

```text
default 268.58 855.84 88
int8 167.48 508.96 88
llama 239.68 694.81 88
replays 3
```

重新测量可沿用[题单生成和参考实现命令](../benchmarks/Maomi.LLM.Decision.Latency/COMMUNITY-100.md)及 [Q4 两种模式的命令](../benchmarks/Maomi.LLM.Decision.Latency/COMMUNITY-100-Q4-INT8.md)。接入其他模块时，保留题号、轮次、随机顺序和耗时字段，按任务替换输出与质量指标。

## 7. 每轮优化的记录模板

| 记录项 | 填写内容 |
|---|---|
| 目标与边界 | 包名、版本、权重哈希、公开入口、主要场景、允许的误差和资源预算 |
| 实验条件 | 提交号、CPU 和指令集、系统与运行时、线程与亲和性、数据版本、分组和随机种子 |
| 瓶颈与改动 | 哪个阶段占了多少时间、实验只改变了什么、预期影响哪些输入 |
| 性能和成本 | 基线、新版与参考的计时范围、分组 P50/P95、吞吐、分配量、峰值内存、最慢样本和重算率 |
| 正确性 | 参考实现、任务质量、最大数值误差、判定变化、选阈值样本与留出样本的结果 |
| 工程验证 | 单线程与并行、批次隔离、取消恢复、资源释放、缺失指令集、打包后加载和实际部署入口 |
| 采用结论 | 默认启用、显式启用或撤回实验的依据，已知退化、复现命令和原始数据路径 |

合并前从干净工作树构建实际消费者。仓库的 [basic 检查](../tools/test-community-decision.ps1)覆盖基础构建和固定夹具，[跨框架脚本](../tools/test-target-frameworks.ps1)检查 NuGet 资产、运行时和 CLI。真实权重另跑对应模型的数值测试，示例见 [JevOS 专项验收](../tests/Maomi.LLM.JevOS.Tests/README.md)。
