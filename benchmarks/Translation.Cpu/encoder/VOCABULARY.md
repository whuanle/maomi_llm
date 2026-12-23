# Marian F32 并发词表投影

2026-12-23，OPUS 英中模型，固定原始 F32 GGUF、贪心解码、最大 160 个生成词元。正式基线为 `7217dedb8350288895d013a9f70288f622d6910c`。[原 CPU 实验](README.md)记录了紧凑 F16 权重和三种 F32 模型的独立引擎对照。这里单独比较新增的 `BatchedAdapter`。该包与前一阶段 `methods.json` 比对的三个 Marian 构建有代码变动，程序集身份以本轮 JSON 的 `assembly` 字段为准。

## 两个独立用户如何调用

从本轮本地源安装 `Maomi.LLM.Runtime.Translation.Marian`，以 `opus-mt-en-zh/gguf/maomi-marian-en-zh-f32.gguf` 的完整路径作为首个参数。下面的[控制台程序](../../../src/Maomi.LLM.Runtime.Translation.Marian/README.md)让两个用户共用模型、调度器和 2 个 CPU 许可，各自维护一个会话。提交两项任务后再等待，结果顺序与提交顺序一致。每个会话在前一项完成后才能提交下一项。

~~~csharp
using System;
using System.Threading.Tasks;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Marian;

var loader = new ModelLoader(
    new() { MaxControlledBytes = 1L << 30, MaxCpuConcurrency = 2 },
    adapters: new ModelAdapterRegistry(MarianTranslationRuntime.BatchedAdapter));
using var scheduler = loader.CpuScheduler;
using var model = loader.Load(args[0]);
await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 2 });
var options = new MarianTranslationSessionOptions { MaxProjectionThreads = 1 };
await using var first = runtime.CreateMarianTranslationSession(model, options);
await using var second = runtime.CreateMarianTranslationSession(model, options);
var results = await Task.WhenAll(
    first.Submit("The server uses TCP port 8080.").Completion,
    second.Submit("Please do not delete the backup.").Completion);
foreach (var result in results)
{
    if (result.Status != InferenceTaskStatus.Completed || result.Output is not { ReachedTokenLimit: false } output)
        throw new InvalidOperationException($"Translation failed or truncated ({result.Status})");
    Console.WriteLine(output.Text);
}
~~~

[本地 NuGet 包实测](example-batched.json)在 .NET 8、9、10、11 上都输出以下两行，保留模型生成的空格。

~~~text
服务器使用 TCP 端口 8080 。
请不要删除备份 。
~~~

`MarianTranslationRuntime.Adapter` 和便捷 `Load` 使用原来的单行路径。选择 `BatchedAdapter` 后，F32 与 AVX2 同时具备时才启用跨请求投影。FMA 可以关闭，F16、Q8_0 和标量实现使用映射权重。F16 的紧凑布局另选 `PackedAdapter`。

## 哪些数据可以共享

每生成一个词元，输出词表需要 65,001 × 512 个浮点权重，按一次遍历约为 126.96 MiB。多个会话即使处于不同源长度和目标位置，各自生成的最后一层隐藏向量仍然是 512 个浮点数。模型实例可以把这些向量作为独立行相乘，共用同一块权重。实际内存流量取决于缓存和内核的分块方式。

- [解码程序](../../../src/Maomi.LLM.Runtime.Translation.Marian/MarianTranslationProgram.cs)在每句的独立事务中维护源 K/V、自注意力 K/V、已生成词元、上限和流式事件。进入词表步骤时复制隐藏向量并让出执行片段。单个活跃解码器或等待队列已满时，就地完成单行计算。
- [模型内共享队列](../../../src/Maomi.LLM.Runtime.Translation.Marian/MarianVocabularyBatch.cs)最多允许一批 8 行在算，另有最多 8 行等待。下一个取得 CPU 许可的请求直接领取已就绪的行。每次取 1,024 列，各参与者利用自己的张量借用计算互不重叠的列。最后一位参与者按词表序扫描，每行同分保留首个词元，最后的填充列接受有限值检查并排除在选词范围外。
- 取消排队请求时将其移出队列，已领取的行使用独立副本。若参与者中途停止或某行出现非有限数值，其余请求可用自己的隐藏向量分别重算。完整投影后才交付选词结果。工作区和引用按批清空，释放请求时清空它的隐藏向量。
- F32 AVX2 实例比普通映射多预留 2,112 KiB，实测常驻受控字节从 348,425,420 增至 350,588,108。每请求另需 2,560 字节。自行限制 `MaxOperationStateBytes` 时至少需 28 MiB 加 2,560 字节。该额度独立于加载器的总受控内存预算和工作区上限。

## 两核原型筛选

[外部诊断构建](vocabulary_build.py)将[试验代码](SharedVocabulary.cs.in)注入独立构建目录。该原型用固定的八个请求端，记录每个词表批次的实际行数、排队时间和未拿到结果的让出次数。取消回收和预算检查由后续正式适配器实现。下表使用 Windows 逻辑 CPU 8、10，固定两个计算许可，每轮预热 10 句，轮换配置顺序，各列为三轮中位数。让出次数为整轮请求在等候词表结果时重新调度的次数。

| 数据 | 方案 | 句/秒 | P95 ms | CPU ms/句 | 平均行数 | 让出次数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [调优 40 句，第一版](vocabulary/v1/summary.json) | 原版 2 会话 | 4.657 | 1948 | 418 | 1 | 0 |
| 同上 | 试验构建 2 会话 | 5.722 | 1900 | 345 | 1 | 0 |
| 同上 | 试验构建 8 会话 | 4.714 | 2650 | 419 | 1 | 0 |
| 同上 | 8 会话，每批由一个参与者处理 | 6.837 | 1886 | 287 | 3.241 | 21,254 |
| [调优 40 句，第二版](vocabulary/v2/summary.json) | 2 会话 | 5.222 | 1947 | 378 | 1 | 0 |
| 同上 | 8 会话，每批由一个参与者处理 | 7.652 | 1594 | 257 | 3.090 | 8,881 |
| 同上 | 8 会话，协作分列 | 7.975 | 1416 | 242 | 3.149 | 4,079 |
| [开发 100 句](vocabulary/dev/summary.json) | 2 会话 | 5.085 | 2025 | 389 | 1 | 0 |
| 同上 | 8 会话 | 6.687 | 2000 | 297 | 1 | 0 |
| 同上 | 8 会话，协作分列 | 9.289 | 1476 | 213 | 3.465 | 991 |

协作分列在第二版同构建中减少了等候结果的调度次数。开发集 8 会话协作版三轮为 9.289、10.602、8.304 句/秒，单行版为 6.687、6.917、4.604。三种开发配置共 900 条输出和 Windows 原始基线全部一致。调优的 840 条按同组首轮输出逐句核对。这些带计数器的结果只用于选择实现。

## 四核、八会话同配额对照

[Windows](../marian-batched/) 用 i5-13600KF 的逻辑 CPU 0、2、4、6，[AMD Linux](../linux/marian-batched/) 用逻辑 CPU 0–3。两版各用一个共享模型、8 GiB 受控预算、4 个 CPU 许可和 8 个会话。8 个客户端闭环提交，每轮先预热 10 句，计时 100 句，原版和合批版按轮交替顺序。下表各列独立取三轮中位数，括号内为最小值和最大值，箭头表示原版到合批版。

| 主机 | 原版句/秒 | 合批句/秒 | 相对原版 | P95 ms | CPU ms/句 | 平均占核 | 受控峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Windows | 13.058（12.302–13.105） | 16.305（13.021–16.399） | 1.249 | 1051 → 828 | 298 → 238 | 3.90 → 3.87 | 570.4 → 572.5 |
| Linux | 9.822（9.808–9.854） | 13.076（12.967–13.249） | 1.331 | 1378 → 1034 | 355 → 233 | 3.50 → 3.04 | 570.4 → 572.9 |

Windows 第三轮发生轻微回退，13.105 → 13.021 句/秒，P95 从 1005 增至 1059 ms。此时 12–15 号 CPU 已开始中译英质量任务。其他轮次也有独立绑核任务，内存带宽和系统负载可能影响波动。Windows 进程峰值中位数为 398.1 → 398.9 MiB，Linux 为 423.7 → 419.4 MiB。两台主机合批版每轮 100 句的托管分配中位数分别为 154.3、148.6 MiB，原版均为 144.8 MiB。

[Windows CT2](../reference/converted-batched/dev/) 和 [Linux CT2](../linux/converted-batched/dev/) 同样在 8 个客户端、4 核和相同的三轮输入下采用最快的实测配置，即一次最多翻译 8 句。CT2 的吞吐中位数分别为 24.427 和 22.700 句/秒，C# 合批版分别达到 0.667 和 0.576 倍。要到最快参考的 1.2 倍，C# 当前吞吐还需分别提高约 80% 和 108%。本次只合并输出词表的矩阵乘法，其余编码、解码和任务调度仍逐会话执行。下一步可按每层耗时定位可合并的注意力和前馈投影，同时测量凑行等待和取消对其他用户的影响。

### 合批适配器的用户数和延迟

每轮 100 句。1 路和 32 路各测一次，8 路用上面三轮的中位数。单用户时只开一个会话，可借用最多 4 个投影线程，单行直接选词。8 路和 32 路共用 8 个会话，每会话 1 个线程。每句的服务时间由整句时间减去等待会话的时间，三个分位数分别统计。

| 主机 | 用户数 | 句/秒 | 整句 P50 / P95 / P99 ms | 等待 P95 ms | 服务 P95 ms | 两秒内句/秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Windows | 1 | 5.585 | 163 / 317 / 352 | <1 | 317 | 5.585 |
| Windows | 8 | 16.305 | 443 / 828 / 906 | <1 | 828 | 16.305 |
| Windows | 32 | 11.402 | 2595 / 3231 / 3406 | 2274 | 1135 | 2.508 |
| Linux | 1 | 6.506 | 140 / 269 / 310 | <1 | 269 | 6.506 |
| Linux | 8 | 13.076 | 548 / 1034 / 1109 | <1 | 1034 | 13.076 |
| Linux | 32 | 13.197 | 2247 / 2799 / 2894 | 1944 | 1021 | 3.035 |

按整句 P95 ≤ 2 秒衡量，两台机器已测的最高通过档位都是 8 个用户。32 路时两台机器都在等待会话上花费接近或超过两秒，Windows 的整体吞吐也下降。9–31 路和长时间持续负载尚待验证。[逐轮审计](quality/vocabulary.json)覆盖 16 份原版和新选项报告共 1,600 句，均完整返回。每条记录的生成 ID、译文、长度和终止条件都与同一份原版基线相同。合批版每轮 CPU 许可峰值均为 4，释放后剩余受控预算均为 0。

## 质量和资源回收

[独立留出集](quality/marian-f32.en-zh.devtest.batched-audit.json)有 1,012 条，[业务集](quality/marian-f32.en-zh.business.batched-audit.json)有 20 条。两个集合都成功返回全部翻译。与原始 C# 逐句比较，生成 ID、译文、源长度、生成长度、停止条件相同。留出集两版 SacreBLEU 均为 31.841，chrF 均为 28.548。业务样本中原有的数字、变量、换行等问题随原译文保留。计时记录仅保存源长度，因此评分文件列出 `unavailable_sourceIds`。另外用相同适配器重放了开发、留出和业务共 1,132 条原始输入，对应的源 ID 文件与原版逐字节一致。

[真实模型测试](../../../tests/Maomi.LLM.RealModel.Tests/TranslationTests.cs)覆盖一个共享运行时下 8 个不同会话，首个流式词元后取消其中一项，另一项完整读取事件，单独一项在第 2 个词元强制 EOS。检查各会话的输出、取消后回滚与重试、超时和释放。另有[内部队列测试](../../../tests/Maomi.LLM.Runtime.Tests/Models/MarianParallelTests.cs)覆盖领取前后取消、失败回退和重用、容量、尾列及同分情形。

[独立 NuGet 消费验证](nuget-batched.txt)用本地源重新打包 Core、Marian 和 M2M100，在 .NET 8–11 运行四种权重。F32 并发翻译两个不同句子，与串行逐个 ID 相同。.NET 11 另跑关闭 FMA、关闭 AVX2、预算差一个字节、加载期间取消和同一份预算并发首载两次。并发首载只成功一次，取消或释放后受控预算归零。

## 逐浮点核对

[独立诊断构建](vocabulary_numeric.py)在每个隐藏向量入队前先计算完整单行的 65,001 个 logits。在原本发布整批结果的位置，按行逐列比对浮点位，包括填充列。这个构建额外保留了每行的单行参考数组，耗时、预算与分配数据仅供诊断。20 条业务句各跑一次，8 个请求端和会话共用 CPU 8、10。

| 加载模型的 FMA 策略 | 检查行数 | 检查浮点数 | 位不同数 | 最大绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| [启用](quality/vocabulary-logits-fma1.json) | 248 | 16,120,248 | 0 | 0 |
| [关闭](quality/vocabulary-logits-fma0.json) | 250 | 16,250,250 | 0 | 0 |

两次运行各自比较相同内核设置下的单行和合批结果。通过 `CpuKernels.Fma` 显式选择，实际策略见 `summary.numeric.usesFma`，`summary.fma` 记录硬件能力。最初仅设置运行时环境变量时，硬件字段仍然为真，因此改用模型加载选项和内核读回值。各批行数由调度时已经就绪的请求决定，单活跃请求直接计算，计数随调度变化。此次多行覆盖 2 到 7 行，8 行和队列已满分支由[单元测试](marian-batched-tests.txt)验证。真实模型套件的[完整日志](marian-batched-real.txt)包含混合取消、超时和流式输出验证。

## 复现

从仓库根目录运行。准备工作沿用[原实验](README.md)中的 Python 依赖、外部模型集、`base` 构建、`source-base` 输入重放和 `quality` 基线。四核的 `run.py` 通过同一个 `formal.lock` 逐个占用测试核，已有完整结果会跳过。构建选项 `BatchedMarian` 只影响 Runner 注册哪个适配器。文件名和日志中的 `b2` 来自共享命令的 beam 参数，只有 QingYi 读取它。Marian 的每步选择始终取最高分，确定性平局取最小 ID。

~~~powershell
$bench = 'benchmarks/Translation.Cpu'
$probe = "$bench/encoder"
$work = 'G:/mt-lab/encoder'
$models = 'G:/models/maomi-bench'
$py = 'G:/mt-lab/ref/venv/Scripts/python.exe'
dotnet build "$bench/Runner" -c Release --artifacts-path G:/mt-lab/marian-batch -p:BatchedMarian=true -p:NuGetAudit=false
python "$bench/run.py" --versions base marian-batch --models marian-f32 --clients 8 --workers 8 --rounds 3 --output marian-batched
python "$bench/run.py" --versions marian-batch --models marian-f32 --clients 1 32 --workers 8 --rounds 1 --output marian-batched
& $py "$probe/vocabulary_quality.py"
& $py "$probe/vocabulary_numeric.py" "$work/verify-logits"
$targets = (Resolve-Path "$probe/SourceIds.targets").Path
dotnet build $probe -c Release --artifacts-path "$work/ids-batched" "-p:CustomAfterMicrosoftCommonTargets=$targets"
$env:MARIAN_BATCHED_IDS = '1'
dotnet "$work/ids-batched/bin/EncoderProbe/release/EncoderProbe.dll" $models "$bench/reference/data" "$work/source-batched" 1280
Remove-Item Env:MARIAN_BATCHED_IDS
~~~

按[统一实验](../README.md)在 Linux 准备原版和合批版本，使用 [linux_models.py](../linux_models.py) 运行以下命令。将结果按统一目录结构复制到 `linux/marian-batched`。备齐两台机器的 CT2 多行和原生报告后，在 Windows 工作区运行 `& $py "$probe/vocabulary_report.py" $work`，同时校验每份文件的排列、输出、CPU 与释放计数。较早的 Windows 基线 Runner 缺少卸载和许可计数字段，摘要保留为空。

~~~bash
python linux_models.py --marian-batch --clients 8 --rounds 3
python linux_models.py --marian-batch --clients 1 32 --rounds 1
~~~

以下两核原型命令用当前源码的外部插桩构建，可以在新命名目录重跑相应配置。历史 v1 与 v2 是不同的临时构建。对归档结果重新核对时省略 `--run`，目录参数分别使用 `v1`、`v2` 和 `dev`。

~~~powershell
& $py "$probe/vocabulary_build.py" "$work/vocab3"
& $py "$probe/vocabulary_run.py" repeat-v1 --build "$work/vocab3" --run
& $py "$probe/vocabulary_run.py" repeat-v2 --build "$work/vocab3" --layouts two group group-coop --run
& $py "$probe/vocabulary_run.py" repeat-dev --build "$work/vocab3" --layouts two eight group-coop --split dev --run
~~~
