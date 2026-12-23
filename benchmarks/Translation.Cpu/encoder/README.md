# Marian、SMALL-100 和 M2M100 的 CPU 解码实验

2026-12-23，基线为 `7217dedb8350288895d013a9f70288f622d6910c`，工作树为 `G:/maomi-translation-base` 和 `G:/maomi-translation`。处理器为 Core i5-13600KF，Windows 10.0.26300，.NET 11.0.0 Release JIT，AVX2、FMA。六个本地权重的 SHA-256 见 [weights.json](weights.json)，每组 JSONL 的 `load` 行记录了程序集哈希、路径、内核、线程及进程亲和性。

这里的计时来自原生 C# 同步会话，覆盖原始字符串进入 `Run` 到返回完整译文与不可变词元列表。独立会话共享模型和 CPU 配额。四核初测见 [matrix](../matrix/)，交替复测见 [light-final](../light-final/)，上游转换和 CPU 参考见 [reference](../reference/)。本目录的双核对照用于选择实现，容量和独立引擎倍数应以相同 CPU、相同排列和相同解码规则的整轮对照为准。

Marian F32 还有可选的 [BatchedAdapter 实验和公开示例](VOCABULARY.md)，多个会话可以在生成不同位置的词元时共同计算输出词表。下文 `release` 数据使用较早构建，F32 走单行词表投影。新增选项有单独的同会话数对照。

## 用公开 API 加载紧凑布局

以下是两个独立的控制台程序。每个示例引用对应模型包及其传递依赖，使用本轮源码构建的本地包。将代码保存为项目的 `Program.cs`，运行时把权重文件路径作为第一个参数传入。两核指一个加载器共享的计算许可，示例只创建一个会话。模型和会话先释放，最后释放调度器。

从下文 [consume.py](consume.py) 创建的临时目录取 `feed`，其中 `0.1.5-encodercheck` 是本地验证版本。以多语程序为例，在包含 `models` 目录的工作目录准备控制台项目，`$feed` 指向该源的绝对路径。Marian 示例把包名末尾的 `M2M100` 换成 `Marian`。已有控制台项目可直接添加包。

~~~powershell
dotnet new console -f net11.0
dotnet add package Maomi.LLM.Runtime.Translation.M2M100 --version 0.1.5-encodercheck --source $feed
~~~

本轮从文档提取下面两个程序，按示例各自仅引用一个模型包，分别编译运行于 .NET 8、9、10、11。三种权重得到的[逐框架实际输出](example-outputs.json) 在四个版本上一致。

### SMALL-100 和 M2M100-418M

引用 `Maomi.LLM.Runtime.Translation.M2M100`。SMALL 可以直接读原始 Safetensors 及相邻的配置、词表和分词文件。418M 使用 Maomi 导出的模型和相邻的配置。一次加载后，三次调用切换目标语言。

~~~csharp
using System;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.M2M100;

var loader = new ModelLoader(
    new() { MaxControlledBytes = 4L << 30, MaxCpuConcurrency = 2 },
    adapters: new ModelAdapterRegistry(M2M100TranslationRuntime.PackedAdapter));
using var scheduler = loader.CpuScheduler;
using var model = loader.Load(args[0]);
using var session = model.CreateM2M100TranslationSession(new() { MaxProjectionThreads = 2 });

foreach (string target in new[] { "en", "ja", "fr" })
{
    var result = session.Run(new("请勿删除备份。", "zh", target));
    if (result.ReachedTokenLimit) throw new InvalidOperationException("Translation truncated");
    Console.WriteLine($"{target}  {result.Text}");
}
~~~

~~~powershell
dotnet run -c Release -- models/small100/model.safetensors
dotnet run -c Release -- models/m2m100-418m/maomi-m2m100-f32/model.safetensors
~~~

SMALL-100 运行结果如下。418M 的英语和日语结果相同，法语为 `Ne supprimez pas la sauvegarde.`。

~~~text
en  Please do not delete the backup.
ja  バックアップを削除しないでください。
fr  Ne supprimez pas les copies de sauvegarde.
~~~

### Marian F16

引用 `Maomi.LLM.Runtime.Translation.Marian`。此例只需要包含分词表的 F16 GGUF。

~~~csharp
using System;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.Marian;

var loader = new ModelLoader(
    new() { MaxControlledBytes = 512L << 20, MaxCpuConcurrency = 2 },
    adapters: new ModelAdapterRegistry(MarianTranslationRuntime.PackedAdapter));
using var scheduler = loader.CpuScheduler;
using var model = loader.Load(args[0]);
using var session = model.CreateMarianTranslationSession(new() { MaxProjectionThreads = 2 });
var result = session.Run("The server uses TCP port 8080.");
if (result.ReachedTokenLimit) throw new InvalidOperationException("Translation truncated");
Console.WriteLine(result.Text);
~~~

~~~powershell
dotnet run -c Release -- models/opus-mt-en-zh/gguf/maomi-marian-en-zh-f16.gguf
~~~

这条消息的实际译文为 `服务器使用 TCP 端口 8080 。`。只有 F16 使用紧凑副本。F32 和 Q8_0 继续调用相应的映射内核。

## 时间花在哪里

[probe.tsv](probe.tsv) 首行单独预热。Marian 用 4 条英文测量，多语模型另加中英、德英各 1 条。开启诊断时进程可用 CPU 8、10，`MaxCpuConcurrency=1`，一个会话。每次阶段切换都结束上一个计时区间。下表是累计墙钟占各测量阶段总和的百分比，前后数值见 [stages.json](stages.json)、[原版事件](diag-before.txt) 和 [优化版事件](diag-after.txt)。

| 布局 | 编码 | 交叉 K/V | 首步解码 | 后续解码 | 词表投影 | 优化后词表投影 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Marian F32 | 10.29 | 1.54 | 5.19 | 34.32 | 47.42 | 51.99 |
| Marian F16 | 20.55 | 3.62 | 5.04 | 31.35 | 38.86 | 40.62 |
| Marian Q8_0 | 10.12 | 1.39 | 5.81 | 42.48 | 39.41 | 40.77 |
| SMALL-100 导出 | 18.83 | 0.71 | 2.74 | 18.33 | 58.78 | 57.91 |
| SMALL-100 原始 | 19.03 | 0.73 | 2.74 | 17.84 | 59.17 | 57.02 |
| M2M100-418M | 10.87 | 1.69 | 6.00 | 46.79 | 34.36 | 32.30 |

`tokenize` 包括交叉缓冲区分配。`cross` 为随源句计算一次的交叉注意力 K/V。`first` 和 `later` 各自截止于词表投影前。`select` 包括选词和进入下一计算片段的开销。`publish` 是反分词，`return` 包括结果封装到释放。进程 CPU 差分受系统时钟粒度影响，短阶段可能显示 0。累计分配用 `GC.GetTotalAllocatedBytes(false)` 估计。插桩会改变 JIT 和调用开销，首轮 418M 整组从 2288 ms 增至 2693 ms，且同轮连沿用原权重的 F32 也从 294 ms 增至 478 ms。阶段计时只用于定位。每次自由选词时 128112 × 1024 的共享词表逻辑读取量从 500.44 MiB 变为约 250.46 MiB，包括每行 2 字节标记。[阶段明细](stages.json) 的 `weight_read_bytes` 每次投影按一次完整权重扫描计，`projection_write_bytes` 每个输出元素计一次 F32 写入，排除了重复分块读取、重叠尾部、偏置、激活及 KV 搬运。以 418M 为例，12 条测量请求包含 108 次解码，目标语言强制步跳过了 12 次词表，96 次实际扫描累计读取 25,212,441,600 字节，写出 49,195,008 字节 logits。硬件实际内存流量需另用性能计数器测量。

## 实现和失败尝试

1. [原版单线程](baseline.jsonl)、[原版双线程](baseline-dual.jsonl) 和 [首轮 Marian 并行](dual-v1.jsonl) 表明短句时小矩阵调度可能抵消收益。最终 [MarianParallelProjection](../../../src/Maomi.LLM.Runtime.Translation.Marian/MarianParallelProjection.cs) 只在 F32 达到 1,048,576 次乘加，或 F16、Q8_0 单行达到 262,144 次乘加时借用空闲配额。调用者也算一个线程。并行切分输出列，65001 列词表的最后 4 列在所有分片汇合后重算，保留 padding logit 和非有限值检查。多行 F16 和 Q8_0 编码沿用各自内核。
2. [V1](pack-v1.jsonl) 在每次读权重时展开 8 个元素。首轮 418M 六句从 2321 ms 增至 2739 ms。[禁用分层 JIT](pack-v1-notier.jsonl) 仍耗时 2907 ms。[双线程 V1](pack-v1-dual.jsonl) 与 [V2](pack-v2-dual.jsonl) 的改善也不稳定。检查反汇编后移除了内层 FMA 模式分支，单改行地址计算仍未解决问题。
3. [V3](pack-v3-dual.jsonl) 将每 4 行按 8 个通道交错。每组保存四个 16 位尾字，首字标记是否需要在展开时处理正负零。每个权重保存符号、偏移 102 后的五位指数、十位尾数。读取时向量化还原 F32，再按原顺序执行乘加和水平归约。构建阶段把每个值还原后逐位验证，包含符号零和最小 F16 次正规数。出现一个不可逆值就对整个矩阵使用原映射。编码器、交叉 K/V 和偏置保持原布局。
4. [V4](pack-v4-f16.jsonl) 将同一内核用于 Marian F16。构建时按四行展开原始 Half，直接写入目标布局。最后一个不完整分组经原映射计算。[压缩消融](f16-pack-ablation/summary.json) 在同一构建中切换默认和紧凑适配器，8 路中位吞吐从 5.718 增至 7.156 句/秒，P95 从 1699 降至 1351 ms，每句 CPU 从 347 降至 275 ms。

[CompactDecoderProjection.cs](../../../src/ModelKernels/CompactDecoderProjection.cs) 由两个包显式链接。仅当选择各自的 `PackedAdapter` 且模型内核启用 AVX2 和 FMA 时建立只读副本。两种 SMALL-100 来源、418M 导出和 Marian F16 可用。普通 `Adapter` 和便捷 `Load` 使用原映射。Marian F32 和 Q8_0 可用并行列投影。会话的 `MaxProjectionThreads` 默认 4，受共享 `MaxCpuConcurrency` 约束。两包均采用增量贪心生成，生成上限 160 含 EOS。SMALL-100 在输入前放目标标记，418M 放源标记并强制生成目标标记。流式增量是十进制词元 ID，完整文字由最终结果提供。

## 两核交替对照

固定 CPU 8、10，掩码 1280，一个模型实例的 CPU 许可总数为 2，受控内存上限为 4 GiB。每次独立进程加载所有指定布局，每个布局都先用独立的 `warmup.en-zh` 首句预热。调优集英文按五个长度档各取 1、2 或 3 条，多语另外从中英、法英前两档取样。轮次顺序依次为原版先、优化版先、原版先。每轮先轮转清单，再按固定种子排列请求，原版和优化版使用相同顺序。完整成功数除以整轮墙钟，P95 取成功延迟升序第 ⌈0.95 n⌉ 个。小样本的 P95 即最大值。每项独立取三轮中位数，范围保存在各组 `summary.json` 的 `rounds` 中。

| 布局 | 每轮句数 | 1 路原版 → 优化 句/秒 | 8 路原版 → 优化 句/秒 | 8 路 P95 ms | 8 路 CPU ms/成功句 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Marian F32 | 5 / 10 | 4.045 → 4.941 | 5.712 → 5.320 | 1692 → 1831 | 336 → 344 |
| Marian F16 | 5 / 10 | 3.886 → 6.349 | 6.517 → 8.286 | 1463 → 1177 | 289 → 214 |
| Marian Q8_0 | 5 / 10 | 6.288 → 9.496 | 10.500 → 12.244 | 933 → 808 | 164 → 164 |
| SMALL-100 导出 | 9 / 9 | 1.739 → 2.568 | 1.812 → 2.472 | 4725 → 3543 | 1096 → 788 |
| SMALL-100 原始 | 9 / 9 | 1.651 → 2.586 | 1.771 → 2.368 | 4960 → 3797 | 1111 → 821 |
| M2M100-418M | 9 / 9 | 0.965 → 1.389 | 0.818 → 1.428 | 10992 → 5969 | 2017 → 1352 |

[1 路](paired/summary.json) 和 [8 路多语](paired-8/summary.json) 使用 V3，Marian F16 在 1 路表中只增加并行。8 路 Marian 采用 [V4 的 10 句组](marian-8/summary.json)，早期 5 条 Marian 输入只能同时占 5 个会话。8 路多语第三轮及 8 路 Marian 第一轮有明显 CPU 占用波动，所有结果保留。F32 最初 8 路回退约 6.9%，[增至 15 条重新交替](f32-recheck/summary.json) 得到 6.008 → 6.001 句/秒，范围 4.920–6.084 和 5.562–6.024，P95 为 2196 → 2175 ms。F32 在饱和负载下没有稳定吞吐增益。

| 布局 | 加载 ms 原版 → 优化 | 模型常驻预算 MiB | 8 路预算高水位 MiB | 8 路轮末工作集 MiB |
| --- | ---: | ---: | ---: | ---: |
| Marian F16 | 25 → 183 | 184.8 → 290.5 | 422.6 → 528.2 | 250.3 → 347.2 |
| SMALL-100 导出 | 101 → 422 | 1377.5 → 1712.1 | 1767.7 → 2102.2 | 1416.0 → 1750.3 |
| SMALL-100 原始 | 895 → 1148 | 1367.7 → 1702.2 | 1757.8 → 2092.3 | 1402.1 → 2137.0 |
| M2M100-418M | 88 → 496 | 1955.4 → 2542.1 | 2651.5 → 3238.3 | 2071.7 → 3125.8 |

受控内存包含权重文件和显式预留。进程工作集会计入文件映射、前一个布局尚未回收的托管对象、运行时和代码。JSONL 的 `PeakWorkingSet64` 是整个进程累计峰值。额外常量按模型实例计费，Marian F16、SMALL 导出和 418M 依次增加 110,804,154、350,781,464、615,231,848 字节。加载后实际读取常量数组，三种模型分别有 49、25、97 个成功重排的矩阵，SMALL 原始和导出格式的矩阵数及元素数一致。每个请求独立持有交叉 K/V 与生成状态，释放模型时去掉常量引用并退还预算。以三轮中位的预算高水位减模型常驻，SMALL 原始格式由单会话 49.5 MiB 增至 8 会话 390.1 MiB，418M 由 90.0 增至 696.1 MiB。两版相应的请求增量相同。

## 单个性能核复测

[紧凑布局对照](single-p/summary.json) 和 [F32、Q8_0 补测](single-mapped/summary.json) 使用逻辑 CPU 8、亲和掩码 256，单客户端、单许可，仍按三轮交替运行。每轮 Marian 5 句，多语 9 句。表内范围为三轮的最小值和最大值。

| 布局 | 原版句/秒与范围 | 优化版句/秒与范围 | 原版 → 优化版 P95 ms |
| --- | ---: | ---: | ---: |
| Marian F32 | 2.193（2.152–2.217） | 2.144（2.055–2.149） | 750 → 798 |
| Marian F16 | 3.066（2.905–3.398） | 3.052（2.990–3.680） | 508 → 513 |
| Marian Q8_0 | 4.681（4.633–5.113） | 5.197（4.847–5.283） | 340 → 339 |
| SMALL-100 原始 | 0.914（0.844–0.998） | 0.995（0.969–1.133） | 1848 → 1903 |
| M2M100-418M | 0.450（0.417–0.589） | 0.642（0.562–0.705） | 4228 → 2985 |

同一轮逐对比较，418M 三轮都提速。SMALL 有一轮退化，P95 中位数也上升。Marian F16 中位吞吐约下降 0.5%，单核场景没有显示出额外 105.7 MiB 常驻副本的稳定收益。两包默认保留映射方式。F32 和 Q8_0 的单线程路径沿用映射内核，每轮只有五句。F32 的回退和 Q8_0 的上升都包含不同时间段系统负载的影响。所有 EncoderProbe 的诊断和 A/B JSONL 文件共 1,901 条请求记录，含独立预热和失败尝试，覆盖 104 个不同的布局与输入组合，按组合复核的译文和词元均一致。

## 便捷 Load 实测

[独立入口](DefaultApi.cs.in) 在本轮优化构建中直接调用 `MarianTranslationRuntime.Load(path)` 或 `M2M100TranslationRuntime.Load(path)`，随后复用同一个翻译器调用 `Translate`。两者默认使用映射适配器。紧凑组通过公开的 `ModelHandle<T>.Load` 传入 `PackedAdapter`，内存预算、会话选项和计算许可与同组便捷入口一致。Marian 为 1 GiB、1 个许可。多语为 4 GiB、`Math.Min(4, Environment.ProcessorCount)` 个许可。这些默认值见 [Marian](../../../src/Maomi.LLM.Runtime.Translation.Marian/MarianTranslationRuntime.cs)、[多语适配器](../../../src/Maomi.LLM.Runtime.Translation.M2M100/M2M100Adapter.cs) 和 [EngineOptions](../../../src/Maomi.LLM.Runtime/EngineOptions.cs)。

[实际运行](default-api.json) 的 .NET 11 进程报告 20 个逻辑 CPU，启动后设亲和性掩码为 1280，只能在 CPU 8、10 上运行。多语默认申请最多四个计算许可。每次加载后先独立翻译一条，测量集每轮 Marian 5 句、多语 9 句。每个配置三轮，映射与紧凑先后顺序交替。共 24 次预热、168 次测量，公开翻译接口返回的文字均与[原版记录](paired/base-1.jsonl)中正常结束的同一条译文一致。此处只核对 `Translate` 返回的文字。

| 模型 | 便捷入口句/秒与范围 | 同预算紧凑组句/秒与范围 | 便捷入口加载 / 首次调用 ms | 紧凑组加载 / 首次调用 ms |
| --- | ---: | ---: | ---: | ---: |
| Marian F32 | 3.086（2.341–3.607） | — | 31 / 420 | — |
| Marian F16 | 2.828（2.773–2.859） | 3.636（3.493–3.755） | 24 / 405 | 121 / 288 |
| Marian Q8_0 | 5.148（4.965–5.222） | — | 20 / 218 | — |
| SMALL-100 原始 | 1.127（1.109–1.142） | 1.687（1.627–1.860） | 928 / 1308 | 1140 / 861 |
| M2M100-418M | 0.401（0.362–0.492） | 0.600（0.470–0.608） | 78 / 3712 | 663 / 2002 |

时间列独立取三轮中位数。共用进程，后续加载可能命中文件缓存、JIT 代码和已加载的依赖。418M 测量期间，CT2 的质量核对进程也使用 CPU 8、10，诊断进程中途调为低于正常优先级。418M 两组平均实际占核数中位数分别为 1.14 和 1.04。待同核质量核对结束，[仅重跑 418M](default-api-418m.json)，两组实际占核数中位数均为 1.92，便捷入口 0.771（0.708–0.796）句/秒，紧凑组 1.188（1.100–1.225）句/秒。加载和首次调用中位耗时分别为 61 / 1787 ms、604 / 1129 ms。重跑的 54 句和 6 次预热也均与原版译文一致。所有便捷入口测量都受 CPU 亲和性限制，整机不限核吞吐仍待独占环境验证。

## 多语模型怎么分配两核

[交叉调度脚本](scheduling.py) 用原始 SMALL-100 和 418M 导出的紧凑适配器，固定逻辑 CPU 8、10 和两个计算许可，受控上限 8 GiB。每轮从调优集每个长度档取英中两句、中英和法英各一句，去重后共 20 条，先用另 10 句预热。三种配置按轮次轮换先后，每轮按同一个种子排列。单客户端使用一个会话和最多两个算子线程。8 个客户端竞争一个或两个会话，拿到会话后才进入翻译。每次计时包含等待。服务时间逐句减去等待后再取 P95。各列为三轮中位数，吞吐括号内为最小值和最大值，详见[逐轮数据](scheduling/results.json)。

| 模型 | 客户端 | 会话 × 每会话线程 | 完整句/秒 | 整句 P95 ms | 等待 P95 ms | 服务 P95 ms | CPU ms/句 | 平均占核 | 受控峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SMALL-100 | 1 | 1 × 2 | 2.019（2.005–2.060） | 805 | <1 | 805 | 914 | 1.88 | 1751.7 |
| SMALL-100 | 8 | 1 × 2 | 1.880（1.828–2.009） | 4711 | 4207 | 881 | 1002 | 1.88 | 1751.7 |
| SMALL-100 | 8 | 2 × 1 | 2.008（1.961–2.225） | 4281 | 3071 | 1458 | 957 | 1.92 | 1800.5 |
| M2M100-418M | 1 | 1 × 2 | 1.042（0.920–1.067） | 1564 | <1 | 1564 | 1786 | 1.89 | 2632.2 |
| M2M100-418M | 8 | 1 × 2 | 1.024（0.917–1.059） | 8436 | 7475 | 1684 | 1851 | 1.90 | 2632.2 |
| M2M100-418M | 8 | 2 × 1 | 1.216（1.024–1.229） | 7625 | 5755 | 2628 | 1614 | 1.94 | 2719.2 |

全部 360 条请求成功。按输入 ID 和模型，与各自第一轮的单客户端输出逐项核对，未发现方向串用、生成词元、译文或终止状态变化。18 次卸载后受控预算都归零。进程工作集与受控预算不同，SMALL 单客户端首轮卸载时仍有约 447.4 MiB 的工作集。多次载入同一权重会重复构建副本，SMALL 和 418M 单客户端的加载中位数分别为 1019 和 625 ms。

对连续单句请求，可保留一个已加载实例和一个会话，让投影使用两核。8 路同时到达时，两个独立会话各设 `MaxProjectionThreads = 1`，共享一个 `MaxCpuConcurrency = 2` 的加载器和同一个模型。在本次三轮里，两种模型的每轮吞吐都提高，整句 P95 都降低。额外会话让 SMALL 和 418M 的受控峰值分别增加 48.8 和 87.0 MiB。两个会话的单句计算时间更长，排队时间更短，第三轮 418M 的整句 P95 只从 9254 降至 9179 ms。每轮 20 条，P95 是第 19 条，不能据此承诺长时间稳定的尾延迟。

## 紧凑布局的流式输出

[独立流式验证](packed_stream.py) 复用同一组 DLL 和两个计算许可，逐模型先预热 1 条，再测 4 条业务和 4 条开发集。每份结果保存事件时刻、全部 ID、最终译文及完成任务可供读取的时间。24 条测量请求共收到 495 个十进制 ID，另有 3 条预热。所有事件序列与各自完成结果的 `GeneratedTokenIds`、原版同步返回逐项一致，完整文本也一致。每个模型的第 4 条业务输入在每次读取后等待 50 ms，仍正常完成。

| `business.01.en-zh` | 第一个 ID | 收到首 ID ms | 读到完整文字 ms |
| --- | ---: | ---: | ---: |
| [Marian F16](stream/marian-f16.json) | 8 | 18.6 | 43.6 |
| [SMALL-100](stream/small100.json) | 22 | 51.7 | 101.8 |
| [M2M100-418M](stream/m2m100.json) | 128102 | 67.8 | 248.2 |

418M 的第一个 ID 是强制中文目标标记。此表记录一条请求的观测时点，使用者可在读取完成对象后显示 `Output.Text`。

## 四核独立引擎初测

[英中 dev100 逐行对照](../reference/audit/converted.marian.json) 使用同一清单、同一排列、8 个请求端、4 个工作会话，每会话 1 线程。Runner 的文件名保留全局 `b2` 参数，Marian、SMALL 和 418M 的实际调用都是固定贪心，该参数只传入 QingYi。CT2 显式设置 beam=1、float32。以下是各自的第 0 轮，不同时间段还有其他核的工作负载，共享带宽会影响吞吐。

[CT2 Marian](../reference/formal/converted/marian.float32.dev.en-zh.100.w4x1.c8.r0.json) 为 11.021 句/秒，P95 为 1084 ms。[F32 原版](../matrix/marian-f32.en-zh.dev100.b2.c8.w4.r0.base.json) 为 7.309 句/秒，[F32 check](../matrix/marian-f32.en-zh.dev100.b2.c8.w4.r0.check.json) 为 8.069 句/秒，P95 为 1395 ms。后者约为 CT2 的 0.73 倍，低于 1.2 倍目标。两版 F32 与 CT2 的 100 条译文、词元和终止条件相同。4 × 1 的 F32 配置无法借用算子线程，单轮速度变化受系统负载影响。

F16 与 CT2 F32 有 99 条一致，第 6 行从生成词元下标 16 出现分歧，F16 末尾多出“来的”。Q8_0 有 77 条一致。这两种布局相对 F32 的精度和输出不同。第 0 轮 F16 原版与紧凑版为 14.010 → 12.133 句/秒，Q8_0 原版与 check 为 20.335 → 18.667 句/秒，均出现回退。此处记录首轮现象，汇总以仓库的正式复测为准。

SMALL-100 使用原始 F32。[原版](../matrix/small100.en-zh.dev100.b2.c8.w4.r0.base.json)、[紧凑版](../matrix/small100.en-zh.dev100.b2.c8.w4.r0.check.json) 和 [CT2](../reference/formal/converted/small100.float32.dev.en-zh.100.w4x1.c8.r0.json) 分别为 2.271、3.494、2.653 句/秒，P95 分别为 4674、2958、4060 ms。紧凑版为原版的 1.54 倍、CT2 的 1.32 倍，单轮超过 1.2 倍。三者 100 句输出 ID、译文及终止状态全部相同，BLEU 26.051、chrF 25.066。

[M2M100-418M 紧凑版](../matrix/m2m100.en-zh.dev100.b2.c8.w4.r0.check.json) 和 [CT2](../reference/formal/converted/m2m100.float32.dev.en-zh.100.w4x1.c8.r0.json) 分别为 1.584 和 1.255 句/秒，单轮约为 1.26 倍。[418M 原版](../matrix/m2m100.en-zh.dev100.b2.c8.w4.r0.base.json) 为 1.372 句/秒，P95 为 7887 ms。紧凑版 P95 为 9132 ms，高于 CT2 的 8717 ms。三者 100 句输出一致，BLEU 25.668、chrF 24.022。

## Windows 四核并发复测

[Windows 的 1 路及 32 路原始数据](../matrix/) 使用 `release`、英中 dev100 第 0 轮、CPU 0、2、4、6 和 8 GiB 受控预算。1 路为一个会话、最多四线程。32 路为四个会话、每会话一个线程，等待空闲会话的时间计入整句延迟。两档各测一次，每个模型都完整返回 100 句。两秒内的吞吐按用时不超过 2,000 ms 的成功句数除以整轮墙钟计算。

| 模型 | 1 路句/秒 | 1 路 P95 ms | 32 路句/秒 | 32 路 P95 ms | 32 路等待 P95 ms | 32 路两秒内句/秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Marian F32 | 6.700 | 258 | 11.025 | 3160 | 2796 | 1.98 |
| Marian F16 | 9.975 | 180 | 17.669 | 1969 | 1700 | 17.14 |
| Marian Q8_0 | 11.919 | 149 | 23.927 | 1429 | 1208 | 23.93 |
| SMALL-100 | 3.343 | 540 | 4.370 | 7962 | 7031 | 0.31 |
| M2M100-418M | 1.840 | 1017 | 2.475 | 14006 | 12387 | 0.10 |

按程序输出的 ID 与同权重 Windows 基线逐行匹配，以上 10 份、Linux 三档 50 份和 Linux 线程分组 12 份合计 7,200 条，译文、生成 ID、长度、限长标记及状态全部一致。以 418M 为例，32 路整句 P95 为 14.0 秒，服务时间 P95 约 2.84 秒。各分位数分别从请求级别统计。短轮在 32 路下排队已经很长，完整吞吐无法代表两秒内的处理量。

### 8 路交替三轮

[每轮记录](../light-final/) 的 `base` 对应原版映射适配器，`release` 对 Marian F16、原始 SMALL-100 和 418M 显式注册 `PackedAdapter`，其余两种 Marian 布局使用映射适配器。两版均设置 8 GiB 预算、4 个许可、4 个会话，每会话只用一个线程。该配置与上文便捷 `Load` 的默认预算和会话数量有区别。每个配置独立预热 10 条，再测 100 条。每轮用同一排列轮换测试顺序，每列取三轮中位数，括号内为最小值和最大值。

| 模型 | 原版句/秒 | 优化句/秒 | 相对原版 | P95 ms 原版 → 优化 | CPU ms/句 原版 → 优化 | 优化版两秒内句/秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Marian F32 | 9.037（8.687–11.194） | 8.750（8.581–11.045） | 0.968 | 1175 → 1214 | 431 → 443 | 8.750 |
| Marian F16 | 12.833（11.313–14.333） | 16.044（12.922–18.550） | 1.250 | 876 → 699 | 297 → 238 | 16.044 |
| Marian Q8_0 | 23.687（21.430–23.942） | 23.846（21.297–23.871） | 1.007 | 462 → 460 | 163 → 164 | 23.846 |
| SMALL-100 | 2.693（2.276–2.741） | 4.276（3.533–4.561） | 1.588 | 4114 → 2536 | 1434 → 888 | 3.079 |
| M2M100-418M | 1.453（1.233–1.475） | 2.273（2.004–2.388） | 1.565 | 8152 → 5027 | 2685 → 1714 | 0.09 |

[逐轮输出审计](quality/light-final.json) 核对了五种布局的 1,500 对 C# 结果。译文、输出 ID、源与目标长度、限长和停止状态均相同。源 ID 由两版分词器独立重放并与单行 CT2 核对。每轮 C# 与同源 CT2 F32 的完全一致数分别为 100、99、77、100、100。跨精度的 F16 和 Q8_0 只给同布局原版对照。

| 显式紧凑布局 | 加载 ms | 受控峰值 MiB | 进程峰值 MiB |
| --- | ---: | ---: | ---: |
| Marian F16 | 82 → 153 | 304.6 → 410.3 | 242.9 → 388.6 |
| SMALL-100 | 894 → 1112 | 1563.9 → 1898.4 | 1420.0 → 1765.8 |
| M2M100-418M | 172 → 607 | 2309.5 → 2894.7 | 2040.8 → 2701.5 |

8 路下，三种紧凑布局的吞吐和 P95 均有改善，代价是首载和常驻开销上升。F32 的每会话线程数是 1，无法发挥增加的算子并行能力。它在三轮中位数上回退约 3.2%。Q8_0 的变化小于轮间波动。

### Windows 合批参考

在[独立的 40 句调优集](../reference/converted-batched/selection.json)上，三款 CT2 F32 模型都选中 1 会话、4 线程、最多 8 行。8 个请求端按相同排列闭环提交，累计到 8 句或收到最后一句才发起一次翻译。每轮有 12 次 8 行和 1 次 4 行调用。以下是[三轮 dev100](../reference/converted-batched/dev/) 的中位数，括号内为范围。C# 使用上表的 4 个会话，P95、CPU 和进程峰值按 C# / CT2 合批排列。

| 模型 | CT2 单行句/秒 | CT2 合批句/秒 | C# / 合批 | P95 ms | CPU ms/句 | 峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Marian F32 | 9.496 | 24.427（23.079–26.792） | 0.358 | 1214 / 426 | 443 / 162 | 399.6 / 549.5 |
| SMALL-100 | 2.970 | 7.732（7.275–8.376） | 0.553 | 2536 / 1317 | 888 / 511 | 1765.8 / 2178.3 |
| M2M100-418M | 1.472 | 4.004（3.895–4.332） | 0.568 | 5027 / 2623 | 1714 / 985 | 2701.5 / 3379.6 |

三款 C# 模型在这组参数下的吞吐均低于合批参考。以 SMALL-100 为例，8 路时单行 CT2 每句消耗 1323 ms CPU，整批调用后降到 511 ms，C# 紧凑布局为 888 ms。两台机器上合计 1,800 条 CT2 合批结果均与单行译文、生成 ID 和终止状态一致，[审计文件](quality/light-final.json) 还记录了每个调用的行数及原始文件摘要。低到达率时，等待其他请求的时间需另测。

## AMD Linux 四核重放

[Ryzen 7 8745H 重放](../linux/light/) 由 [linux_models.py](../linux_models.py) 启动，Ubuntu 26.04，.NET 11.0.0，自包含 linux-x64，CPU 0–3。该机运行时报告 AVX2、FMA、AVX-512 均可用。两款模型的紧凑副本使用 AVX2 + FMA 内核。每轮 100 条英中 dev，8 路按三轮吞吐中位数记录，1、32 路各 1 轮。下表单位为完整句/秒。

| 模型 | 1 路原版 → 优化 | 8 路原版 → 优化 | 32 路原版 → 优化 | 8 路 P95 ms 原版 → 优化 |
| --- | ---: | ---: | ---: | ---: |
| Marian F32 | 3.510 → 6.331 | 11.679 → 11.630 | 11.545 → 11.624 | 964 → 923 |
| Marian F16 | 3.233 → 10.130 | 11.611 → 30.155 | 11.580 → 29.919 | 962 → 352 |
| Marian Q8_0 | 5.145 → 9.257 | 18.586 → 18.851 | 19.272 → 18.802 | 581 → 577 |
| SMALL-100 | 2.031 → 3.349 | 2.900 → 6.827 | 2.840 → 6.636 | 3894 → 1589 |
| M2M100-418M | 1.106 → 1.931 | 1.663 → 3.838 | 1.619 → 3.566 | 6772 → 2915 |

单客户端可以借用三个空闲 CPU 许可执行投影。8 路和 32 路都通过四个会话执行，单会话配置一个线程。Marian F32 在 8 路略降，Q8_0 在 32 路的 P95 从 1793 增至 1827 ms。紧凑副本下，SMALL 和 418M 从 8 增至 32 客户端时，吞吐分别降至 6.636、3.566 句/秒，整句 P95 升至 5184、9771 ms。同机业务进程也会影响这组数据。

在同一台 AMD 主机上，[CT2 的三轮单行调用](../linux/light/) 也用 8 个请求端、4 个工作会话、每个会话 1 个线程，F32 贪心。Marian、SMALL、418M 的中位吞吐依次为 11.801、2.730、1.548 句/秒，P95 为 918、3962、6995 ms。对应 C# F32 优化版分别为单行 CT2 的 0.986、2.501、2.480 倍，每轮 100 句的输出 ID、译文和终止状态全部相同。多行合批会改变独立引擎的吞吐，单行倍数仅适用于这一种调用方式。

同一台机器上，CT2 还分别测试了 [3 个合批配置](../linux/converted-batched/selection.json)。每款模型在 40 句调优集上都选中每批最多 8 行、一个工作会话、4 个线程。按相同的三轮 dev100 排列，8 个请求端闭环提交，每轮实际调用 12 次 8 行和最后 1 次 4 行。以下对照使用[合批原始记录](../linux/converted-batched/dev/)。每列独立取三轮中位数，括号内为吞吐范围，耗时、CPU 和进程峰值均按 C# / CT2 排列。

| 模型 | C# 句/秒 | CT2 合批句/秒 | C# 倍数 | P95 ms | CPU ms/句 | 峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Marian F32 | 11.630（11.570–11.672） | 22.700（22.429–22.725） | 0.512 | 923 / 446 | 338 / 176 | 409 / 392 |
| SMALL-100 | 6.827（6.765–6.861） | 5.212（5.171–5.226） | 1.310 | 1589 / 1779 | 575 / 767 | 1786 / 1410 |
| M2M100-418M | 3.838（3.732–3.848） | 3.371（3.333–3.428） | 1.139 | 2915 / 2679 | 1021 / 1185 | 2646 / 2038 |

这里的最快参考取相同 CPU 上实测的单行和合批中位吞吐较高者。三款模型均由合批胜出，900 条合批结果都与对应原生 F32 及单行 CT2 输出一致。只有 SMALL-100 超过 1.2 倍，三款都未到 1.5 倍。418M 的吞吐提高 13.9%，整句 P95 却高了 236 ms。按每条请求两秒内完成的成功句数计算，418M 的 C# 和 CT2 分别为 1.924 和 0.674 句/秒。该试验的合批队列等到凑满 8 行或整轮最后一条才提交，低到达率时需另测凑批等待。

四核还要决定把 CPU 许可给单句投影，还是分给不同用户。以下只比较优化版在同一第 0 轮排列和 8 个请求端下的结果，取 [1 × 4 和 2 × 2](../linux/partition/) 及 [4 × 1](../linux/light/) 三组。每个单元依次给出完整句/秒、整句 P95 ms 和平均占核数。两个算子线程表示上限，编码、取词和尾段不一定用满许可。

| 模型 | 1 会话 × 4 线程 | 2 会话 × 2 线程 | 4 会话 × 1 线程 |
| --- | ---: | ---: | ---: |
| Marian F16 | 9.991 / 914 / 2.36 | 16.174 / 611 / 2.99 | 30.155 / 349 / 3.84 |
| SMALL-100 | 3.354 / 2779 / 2.96 | 4.352 / 2246 / 3.32 | 6.861 / 1589 / 3.92 |
| M2M100-418M | 1.916 / 4939 / 2.95 | 2.445 / 4132 / 3.24 | 3.848 / 2842 / 3.93 |

这一轮 8 路重载下，三个模型都在 4 × 1 时得到最高吞吐和最低 P95。SMALL 受控峰值从 1752.1 增至 1897.6 MiB，418M 从 2633.7 增至 2894.7 MiB。适用于相同权重共享一个加载器与模型、每个独立用户占用一个可复用会话的场景。

## 数值与质量复核

Windows 紧凑布局质量验收使用 `check`，四核交替复测使用 `release`，双核调度和紧凑流式验证使用 `encoder/scheduling`。程序集文件的 SHA-256 随构建目录及调试信息变化。使用 [methods.ps1](methods.ps1) 按元数据顺序读取方法体，将长度和原始字节逐项追加到 SHA-256，三个构建中 Marian 的 218 个方法体与 M2M100 的 420 个方法体分别得到相同摘要，详见 [methods.json](methods.json)。此检查仅覆盖上述三个 Windows 构建的两个模型程序集。新增 Marian 合批版和 Linux 版本的文件标识见各自的逐轮记录。

[M2M100 原映射](m2m-mapped.txt) 与 [紧凑布局](m2m-packed.txt) 先按固定索引验证了 53 个参考文件。每个模型的 19 个检查点覆盖位置与词嵌入、编码器、首步和第二步 logits、自注意力与交叉 K/V。两版 C# 的 38 个 SHA-256 逐个一致。两个模型的缓存第二步与同一 C# 完整前缀重算最大绝对误差都为 0。与外部冻结完整前缀相比，418M 和 SMALL 的缓存 logits 最大绝对误差分别为 4.0531×10⁻⁶ 和 3.0518×10⁻⁵。

[Marian 真实模型](marian-real.txt) 验证 224,679 条规范化规则、168 条反分词、66 条分词、三种布局的 Scalar 与 Auto 计算、13 个损坏分词张量、取消和重试。各布局六个外部数值检查点最大误差为 F32/F16 1.71661×10⁻⁵、Q8_0 2.47955×10⁻⁵。额外的 F16 紧凑路径通过七个检查点和完整贪心 ID 检查。[Marian 单测](marian-tests.txt) 与 [多语矩阵单测](m2m-tests.txt) 覆盖非对齐尾列、写入边界、禁用 FMA、无法无损表示的数值和取消。

[输入词元重放](source-ids.json) 单独调用每个构建的模型分词器，包含语言标记、wrapper 和 EOS。原版和优化版的 Marian F16、F32、Q8_0 各有 1,132 对，三种精度的源 ID 文件也逐字节相同。SMALL-100 原始和 418M 导出各 11,160 对，全部相同。额外检查的两版 SMALL 导出也与原始权重的分词完全一致。多语样本包括中、英、日、法之间 10 个方向的 dev 和 devtest，另含中英双向业务样本。使用发布者分词器生成的 [输入哈希](../reference/lengths/) 比较 dev 共 2,100 项，使用 [独立 CT2](../reference/formal/converted/) 的英中输出比较 300 条源 ID，均完全一致。计时程序只返回源长度，审计里的 `unavailable_sourceIds` 由此产生。再用 [28 条业务参考](../reference/audit/converted-smoke.json) 核对 Marian F32 英中 20 条、SMALL 和 418M 各方向各 2 条。上游 Transformers、同源转换 CT2 和两版 C# 的输出词元、译文及终止状态都一致，另行重放的源词元也与两套上游记录逐项一致。

[18 组质量对照](quality/) 包含英中 devtest 5,060 对、中英 devtest 2,024 对、中英和法英 dev 400 对、业务 140 对，共 7,624 对。两版译文、生成 ID、源和目标长度、限长和终止状态全部一致。每版完整返回 7,617 条，其余 7 条在两版都重复到上限。按完整清单逐句对比，失败的译文按空字符串计分。每项 BLEU 和 chrF 都使用一条参考译文。评分和输出 ID 可从对应的 `*.audit.json` 与同名的 `base`、`check` 报告重算。另行验收的 [Marian F32 合批版](VOCABULARY.md)使用同一英中留出集和业务集，其 1,032 对记录单独计数。

| 数据 | 完整成功 | 两版输出相同 | BLEU | chrF |
| --- | ---: | ---: | ---: | ---: |
| [Marian F32 英中 devtest](quality/marian-f32.en-zh.devtest.audit.json) | 1012 / 1012 | 1012 | 31.841 | 28.548 |
| [Marian F16 英中 devtest](quality/marian-f16.en-zh.devtest.audit.json) | 1012 / 1012 | 1012 | 31.829 | 28.540 |
| [Marian Q8_0 英中 devtest](quality/marian-q8_0.en-zh.devtest.audit.json) | 1012 / 1012 | 1012 | 31.808 | 28.566 |
| [SMALL-100 英中 devtest](quality/small100.en-zh.devtest.audit.json) | 1011 / 1012 | 1012 | 27.139 | 25.026 |
| [M2M100-418M 英中 devtest](quality/m2m100.en-zh.devtest.audit.json) | 1009 / 1012 | 1012 | 27.193 | 25.083 |
| [SMALL-100 中英 devtest](quality/small100.zh-en.devtest.audit.json) | 1011 / 1012 | 1012 | 19.976 | 50.043 |
| [M2M100-418M 中英 devtest](quality/m2m100.zh-en.devtest.audit.json) | 1011 / 1012 | 1012 | 19.181 | 49.910 |
| [SMALL-100 中英 dev](quality/small100.zh-en.dev.audit.json) | 100 / 100 | 100 | 21.331 | 50.051 |
| [M2M100-418M 中英 dev](quality/m2m100.zh-en.dev.audit.json) | 100 / 100 | 100 | 21.439 | 50.236 |
| [SMALL-100 法英 dev](quality/small100.fr-en.dev.audit.json) | 99 / 100 | 100 | 39.322 | 64.384 |
| [M2M100-418M 法英 dev](quality/m2m100.fr-en.dev.audit.json) | 100 / 100 | 100 | 39.311 | 65.562 |

M2M100-418M 的英中 devtest 有三条在两版中都重复到第 160 个生成词元。第 4 行反复输出“广播电台”，末尾循环为 `8866, 35687, 32369, 11733`。第 273 行的“联邦”对应 `17017, 48437`。第 361 行的“小”对应 `2564`。三条都强制写入 EOS 2，原始生成 ID 和部分译文均保留。正常停止的输出仍有错译，例如第 75 行将 `AUD$45 million` 译为“4500万美元”，第 194 行将 `caucus` 译为“混乱”。

SMALL-100 英中 `flores200.devtest.0465.en-zh` 的源句描述埃及大金字塔。两版输出都以 ID 22 开始，接着循环 79 次 `14480, 8162`（“古代”），最终强制 EOS 2。418M 在相同输入上正常生成了金字塔的译文。第 361 行的 SMALL-100 译文出现“小小小小狗”，虽然正常终止，仍将小型猎物误译成了狗。

中译英两组各有一句在第 160 个词元强制写入 EOS 2。SMALL-100 的第 83 行反复输出 `Army's`，末尾循环为 `759, 6295, 12, 55`。418M 的第 341 行反复输出 `brave`，末尾循环为 `3265, 470`。[独立 418M 参考](../reference/audit/converted.devtest.m2m100.zh-en.json)的 1,011 条正常输出与两版 C# 都逐词元一致，限长句在下标 159 处保留了 470。两款模型均将第 121 行的“邮票”误译成 `postcard`。第 361 行把猫科动物捕食的蜥蜴译成牛或乌龟，418M 还颠倒了捕食关系。原版与紧凑版均有这些问题。

SMALL-100 法英 `flores200.dev.0074.fr-en` 在两版中都出现了重复的 `-de`，末尾词元反复交替为 235、7，直至第 160 个词元强制 EOS。该句计入逐句对照，成功吞吐剔除它，质量评分使用空译文。418M 在相同输入上生成 84 个词元后正常结束。

[跨精度对照](quality/precision-devtest.json) 使用同一基线构建和同一英中 devtest 顺序，三种布局均完成 1,012 句。F32、F16、Q8_0 的 BLEU 分别为 31.841、31.829、31.808，chrF 分别为 28.548、28.540、28.566。相对 F32，F16 有 8 句译文和输出 ID 不同、7 句长度不同。Q8_0 有 236 句译文和输出 ID 不同、156 句长度不同。F16 第 34 行从输出下标 2 开始分歧，Q8_0 第 3 行从下标 19 开始分歧。精度布局差异需要与同一文件前后版本的回归分开核算。

Marian F16 的 1,012 条英中输出中，自动检查标出 30 条源数字未逐字保留。逐句复核可见不同成因。第 51 行的 12.00 GMT 译为“格林尼治时间12时”，第 121 行的 1,000th 译为“第一千”，数值都正确。第 8 行丢失年份和销量增长信息，第 75 行丢失 4,500 万澳元，第 194 行在“但后来说,”处自行结束，未交代继续参选。第 472 行把 four year old 译成 14 岁且通过了数字检查。完整 EOS 与源文语义完整性需分别核查。

[业务样本](../reference/data/business.en-zh.jsonl) 与 [中译英样本](../reference/data/business.zh-en.jsonl) 每方向 20 句，每个模型和方向都 20/20 返回完整结果。140 对输出均保持译文、源长度、输出 ID、生成长度、限长和状态一致。下表按方向独立计算，中文目标使用 SacreBLEU 2.5.1 的 `zh`，英文用 `13a`，chrF 采用字符 1–6 元组、β=2，完整签名见 [逐项审计](quality/)。

| 模型 | 英中 BLEU / chrF | 中英 BLEU / chrF |
| --- | ---: | ---: |
| Marian F32 | 35.706 / 44.427 | — |
| Marian F16 | 35.751 / 44.430 | — |
| Marian Q8_0 | 35.751 / 44.430 | — |
| SMALL-100 | 37.047 / 48.665 | 36.613 / 53.884 |
| M2M100-418M | 32.904 / 42.454 | 36.007 / 53.088 |

原始业务问题在两版都能复现。自动检查的 `missingLiterals` 会把 `250 ms` 译为“250 毫秒”也标为缺少 `ms`。以下为人工复核的语义和格式问题。

- `business.02.en-zh` 的 “Sign out on all devices?” 被两款多语模型译成“登录”，把操作方向反转。
- `business.09.en-zh` 的 `Hello, {name}! Your order {{order_id}} is ready.` 被 Marian F16 译为“你好,请点菜”，418M 丢掉两个变量，SMALL 只保留订单变量。
- `business.12.en-zh` 的 4.2 km 被 418M 译成 4 公里。`business.16.en-zh` 的末句发车时间 19:40 被 SMALL 漏掉。
- `business.07.zh-en` 要求先运行命令再编辑配置。418M 返回 “Edit config.yaml before running git status.”，颠倒操作顺序。`business.10.zh-en` 的查询参数分隔符 `&` 被 SMALL 改成了空格加 `and`。
- `business.03.en-zh` 的 89.50 和 AB-20491、`business.14.en-zh` 的禁止重启语义在 Marian F16 和两款多语模型上均保留。`business.15.en-zh` 的换行都被合并。

[本地包消费](nuget-consumer.txt) 在独立目录打包 Core 和两个模型包，实际用 PackageReference 运行 .NET 8、9、10、11，均完成三款模型的取消、复用、固定输出 ID 与卸载检查。.NET 11 另测禁用 FMA 和禁用 AVX2。三款模型在预算比实际常驻少一个字节时都拒绝加载，拿到常驻配额后取消可回收预算，共享单份容量并发首载两次时只允许一次成功，卸载后预算归零。首次离线还原缺少框架引用包，[失败日志](nuget-missing-ref.txt) 保留，最终脚本同时使用本地构建源和机器已有的框架包缓存。

在这一阶段之后，又对 [Marian F32 跨会话投影](VOCABULARY.md)做了额外数值检查。[发布者留出集分词](../reference/lengths/devtest/)增加了 Marian 英中，以及 SMALL-100、M2M100-418M 的英中和中英两个方向。五组各 1,012 条，原版和优化版独立重放的输入长度与每条源 ID 的 SHA-256 均和发布者分词器一致，见 [source-ids.json](source-ids.json) 的 `publisherDevtest`。

## 环境和适用范围

本目录的内核、单核及双核对照使用 Intel Windows x64 JIT。禁用 AVX2 的试验覆盖该主机的标量回退。ARM 与 NativeAOT 尚待实机验证。其他平台及四核并发数据按[统一实验报告](../README.md)的主机和配置解读。正式留出集对 Marian 做了英中完整生成，对 SMALL-100 和 418M 做了英中双向完整生成。其他语向的完整 devtest 只重放了分词。源 ID 独立重放在 Windows 上执行。AMD Linux 的 418M 中译英记录可直接核对源长度、生成 ID、译文、生成长度和停止条件。五档各一至三条的调优组适合观察调度开销，P95 容易被单句主导。

## 复现

在仓库根目录运行。模型安装目录见 [Program.cs](Program.cs)，分层语料和 Python 环境见 [参考套件说明](../reference/README.md)。新的 A/B 输出应写入独立目录。单独对已有目录调用 `compare.py` 只重新校验并汇总。`f16-pack-ablation` 将两个二进制参数都指向优化版，脚本分别设置 `ENCODER_PACKED=0` 与 `1`。

~~~powershell
$probe = 'benchmarks/Translation.Cpu/encoder'
$work = 'G:/mt-lab/encoder'
$models = 'G:/models/maomi-bench'
$original = 'G:/maomi-translation-base'
$py = 'G:/mt-lab/ref/venv/Scripts/python.exe'
dotnet build $probe -c Release --artifacts-path "$work/repro-base" "-p:OriginalTree=$original" -p:NuGetAudit=false
dotnet build $probe -c Release --artifacts-path "$work/repro-opt" -p:NuGetAudit=false
$base = "$work/repro-base/bin/EncoderProbe/release/EncoderProbe.dll"
$opt = "$work/repro-opt/bin/EncoderProbe/release/EncoderProbe.dll"
python "$probe/compare.py" "$work/rerun" --models $models --base $base --opt $opt --clients 8 --per-group 2
python "$probe/compare.py" "$work/single" --models $models --base $base --opt $opt --clients 1 --threads 1 --mask 256 --layouts f16,small100-raw,m2m100-418m
python "$probe/compare.py" "$work/single-mapped" --models $models --base $base --opt $opt --clients 1 --threads 1 --mask 256 --layouts f32,q8_0
dotnet build $probe -c Release --artifacts-path "$work/defaults" -p:ProbeDefaultApi=true -p:NuGetAudit=false
dotnet "$work/defaults/bin/EncoderProbe/release/EncoderProbe.dll" $models $probe "$work/default-api.json" 1280
dotnet "$work/defaults/bin/EncoderProbe/release/EncoderProbe.dll" $models $probe "$work/default-api-418m.json" 1280 m2m100-418m
python "$probe/compare.py" "$probe/paired-8"
python "$probe/evidence.py"
python "$probe/consume.py" $work $models
~~~

`profile.py` 生成独立的源文件和 MSBuild 目标。仅在单会话诊断中使用。第二次调用使用同一权重文件与优化版布局。原始文件中 `round=0` 为预热，`round=1,2` 为诊断轮。

~~~powershell
python "$probe/profile.py" "$work/diag" --original-tree $original
python "$probe/profile.py" "$work/diag-after"
$layouts = 'f32,f16,q8_0,small100,small100-raw,m2m100-418m'
dotnet "$work/diag/bin/EncoderProbe/release/EncoderProbe.dll" $models "$work/before.jsonl" 1280 1 1 2 $layouts > "$work/before.txt"
$env:ENCODER_PACKED = '1'
dotnet "$work/diag-after/bin/EncoderProbe/release/EncoderProbe.dll" $models "$work/after.jsonl" 1280 1 1 2 $layouts > "$work/after.txt"
Remove-Item Env:ENCODER_PACKED
~~~

`SourceIds.targets` 只供诊断构建访问包内分词器。`source_ids.py` 需要先准备 `reference/lengths` 和 `reference/formal/converted`。两版源 ID 原始数组写在外部目录，仓库保留摘要与差异。`light_audit.py` 还需先用 [light_series.py](../light_series.py) 备齐 `light-final` 的三轮文件。`--scale` 同时读取 `matrix` 的两档 Windows 并发和 `linux/light`、`linux/partition` 的重放文件。`base`、`release` 路径和构建选项见[统一实验报告](../README.md)。

~~~powershell
$targets = (Resolve-Path "$probe/SourceIds.targets").Path
$data = 'benchmarks/Translation.Cpu/reference/data'
dotnet build $probe -c Release --artifacts-path "$work/ids-base" "-p:OriginalTree=$original" "-p:CustomAfterMicrosoftCommonTargets=$targets"
dotnet build $probe -c Release --artifacts-path "$work/ids-check" "-p:CustomAfterMicrosoftCommonTargets=$targets"
dotnet "$work/ids-base/bin/EncoderProbe/release/EncoderProbe.dll" $models $data "$work/source-base" 1280
dotnet "$work/ids-check/bin/EncoderProbe/release/EncoderProbe.dll" $models $data "$work/source-check" 196608
python "$probe/source_ids.py" $work --devtest
python benchmarks/Translation.Cpu/run.py --versions release --models marian-f32 marian-f16 marian-q8_0 small100 m2m100 --clients 1 32 --rounds 1 --output matrix
& $py "$probe/light_audit.py" $work --scale --batches
~~~

使用 [统一 Runner](../Runner/Program.cs) 的 `base` 和 `check` 构建，约定路径为 `$env:MT_LAB/<版本>/bin/Runner/release/Runner.dll`，缺省根目录 `G:/mt-lab`。首批 16 组质量对照用 `quality.py` 独立固定顺序、预热 10 条，8 个请求端共用两个会话，每个会话一条计算线程。两版质量进程分别绑逻辑 CPU 8、10 和 16、17，418M 英中 devtest 的优化版在基线与单核复测结束后使用 CPU 8、10。不能从这批数据推导速度倍数。`--case` 可只跑一个或多个 `模型.方向.拆分`，例如 `marian-f16.en-zh.devtest`。已有文件会跳过，复测时可用 `--out` 指定新的结果目录。质量脚本保留限长和空输出，失败项在严格评分时使用空译文。

~~~powershell
$runner = 'benchmarks/Translation.Cpu/Runner'
dotnet build $runner -c Release --artifacts-path G:/mt-lab/base "-p:SourceRootDir=$original/src"
dotnet build $runner -c Release --artifacts-path G:/mt-lab/check -p:PackedM2M=true -p:PackedMarian=true
& $py "$probe/quality.py" --run base --mask 1280
& $py "$probe/quality.py" --run check --mask 1280 --case m2m100.en-zh.devtest
& $py "$probe/quality.py" --run check --mask 196608
& $py "$probe/quality.py" --run check --mask 61440 --case small100.zh-en.devtest
& $py "$probe/quality.py" --run base --mask 61440 --case small100.zh-en.devtest
& $py "$probe/quality.py"
& $py benchmarks/Translation.Cpu/reference/score.py "$data/devtest.en-zh.jsonl" "$probe/quality/marian-f32.en-zh.devtest.base.json" "$probe/quality/marian-f16.en-zh.devtest.base.json" "$probe/quality/marian-q8_0.en-zh.devtest.base.json" --round 0 --out "$probe/quality/precision-devtest.json"
~~~

两组额外的中译英 devtest 使用 8 个请求端、4 个独立会话、一个共享调度器和 4 个 CPU 许可。SMALL-100 用 Windows 逻辑 CPU 12–15，通过上面的 `--case` 单独启动。418M 用 AMD Linux 逻辑 CPU 4–7，掩码 240，在 Linux 测试目录执行 [python linux_reverse.py --m2m100](../linux_reverse.py)。`check` 文件由 Linux `release` 构建以 `PackedAdapter` 运行。两边均将 1,012 行按 20261223 打乱，独立预热 10 句。将 Linux 的 `out/multilingual` 两版输出放入 `quality` 后，运行 `& $py "$probe/quality.py" --case m2m100.zh-en.devtest` 生成评分。每款模型的两版均在同一台主机上运行。

双核交叉调度和流式试验共用同一份 Runner 项目的模型 DLL。前者直接调用 Runner，后者在独立临时目录编译[原流式示例](../Streaming/Program.cs)，替换两个模型的适配器并设为 2 个 CPU 许可。`scheduling.py` 省略 `--run` 时仅读取并审核已有结果。流式比较需要 [matrix](../matrix/) 中的英中基线及 `quality` 中的业务基线。

~~~powershell
dotnet build $runner -c Release --artifacts-path "$work/scheduling" -p:PackedM2M=true -p:PackedMarian=true -p:NuGetAudit=false
& $py "$probe/scheduling.py" --run
& $py "$probe/packed_stream.py"
& "$probe/methods.ps1" | ConvertTo-Json
~~~

测试命令中的 `network-parallel` 和 `network-packed` 只改变权重布局。

~~~powershell
$assets = 'F:/workspace/maomi_llm/artifacts'
$golden = "$assets/marian-inference-migration/20261209-01a25999/community-native/m2m100/reference-v1"
dotnet build tests/Maomi.LLM.M2M100.Tests -c Release --artifacts-path "$work/mtest"
dotnet build tests/Maomi.LLM.Runtime.Tests -c Release --artifacts-path "$work/rtest"
dotnet build tests/Maomi.LLM.RealModel.Tests -c Release --artifacts-path "$work/real"
$m2m = "$work/mtest/bin/Maomi.LLM.M2M100.Tests/release/Maomi.LLM.M2M100.Tests.dll"
dotnet $m2m --parallel
dotnet $m2m $models $golden network-parallel
dotnet $m2m $models $golden network-packed
dotnet "$work/rtest/bin/Maomi.LLM.Runtime.Tests/release/Maomi.LLM.Runtime.Tests.dll" --suite translation --fixtures tests/fixtures
dotnet "$work/real/bin/Maomi.LLM.RealModel.Tests/release/Maomi.LLM.RealModel.Tests.dll" --suite translation --assets "$assets/model-research" --models $models
~~~
