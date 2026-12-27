# 三款 FP32 翻译模型的词表筛选

在 Windows 11、i5-13600KF、.NET 11 Release 上重复三轮。分别取每列中位数。每组三个值依次是 e95b784 的 BatchedAdapter、新增的 FilteredAdapter、CTranslate2 4.9.3。[各轮测量和输出摘要](rounds.csv)

| 英译中 | 句/秒 | P95 毫秒 | CPU 毫秒/句 | 峰值工作集 MiB | 加载毫秒 |
|---|---:|---:|---:|---:|---:|
| Marian | 25.56 / 35.05 / 28.49 | 508 / 374 / 471 | 147 / 107 / 137 | 437 / 507 / 550 | 103 / 700 / 321 |
| SMALL-100 | 9.48 / 11.84 / 8.00 | 1360 / 1130 / 1445 | 402 / 324 / 479 | 1848 / 1967 / 2179 | 1137 / 3399 / 1051 |
| M2M100-418M | 4.72 / 5.84 / 4.32 | 2657 / 2285 / 2228 | 790 / 650 / 893 | 2754 / 2885 / 3381 | 581 / 2871 / 1498 |

Marian 吞吐提高 37.1%，P95 降低 26.5%，三轮中一轮达到 37 句/秒，三轮的 P95 均高于 334 毫秒。SMALL-100 吞吐提高 24.9%，P95 降低 16.9%。M2M100-418M 吞吐提高 23.9%，P95 降低 14.0%。两款多语模型均未达到降低 25% 的目标。M2M100-418M 的 P95 比同期 CT2 高约 57 毫秒。索引增加了加载时间和工作集，适合长驻进程。

三款模型共 900 次候选回放，对照原始记录、本次基线与 CT2 的生成 ID、译文、生成长度、输入词元数、源词元数及长度上限标记均一致。每个模型每轮重复同一批 100 条输入。以生成超过 40 个词元的请求观察长尾，三轮合计 Marian 有 18 次，平均延迟由 562 降至 435 毫秒。SMALL-100 有 42 次，由 1335 降至 1112 毫秒。M2M100-418M 有 57 次，由 2507 降至 2069 毫秒。

每轮使用同一份 FLORES-200 dev 100 条乱序输入，另取 10 句预热。进程绑定逻辑核 0、2、4、6，八个闭环客户端。每组依次执行三个进程，每轮轮换起始引擎。单句耗时包含排队、分词、编码、生成、反分词，P95 取最近秩。Marian 使用四个专用线程，另外两款使用八个同步会话共享四个计算许可。CT2 为单实例四线程、八句批次。三者均使用贪心解码，最多 160 个新词元。机器有后台负载，尤其要结合逐轮记录看延迟波动。

## 接入

在加载模型时选用对应家族的适配器。下面用 Marian 演示，SMALL-100 和 M2M100-418M 使用 `M2M100TranslationRuntime.FilteredAdapter`。同一模型的并发请求使用各自的会话，`MaxProjectionThreads = 1` 允许解码侧合批。

```csharp
var loader = new ModelLoader(
    new() { MaxControlledBytes = 1L << 30, MaxCpuConcurrency = 4 },
    adapters: new(MarianTranslationRuntime.FilteredAdapter));
using var scheduler = loader.CpuScheduler;
using var model = loader.Load(path);
await using var runtime = model.CreateInferenceRuntime(new()
{
    WorkerCount = 4, MaxSessions = 8, MaxQueuedTasks = 8, UseDedicatedWorkers = true
});
await using var session = runtime.CreateMarianTranslationSession(
    model, new() { MaxProjectionThreads = 1 });
var result = await session.Submit("Check the invoice again.").Completion;
Console.WriteLine(result.Output?.Text);
```

筛选需要 .NET 10+、AVX2、FMA、AVX-VNNI 和可合批的模型。索引在加载时构建，Marian 预留 33 MiB，另外两款各约 127.58 MiB，包含词表码、每列元数据、中心向量与八行输入缓冲。单独执行的请求沿用原来的完整投影。已有 BatchedAdapter 适合预算较紧的服务。缺少指令集、索引构建时权重不满足数值范围或本次输入越界时，运行库执行原有投影。

## 怎样保留原始生成 ID

每个解码步都需要从 65,000 或 128,112 个候选中选出最高分。Marian 按原始 FP32 扫描一次约需读取 127 MiB。筛选把每 32 列打包在一起，按四个通道交错，在同一权重分块上轮流计算就绪的请求。SMALL-100 各行共享较大的偏移，用均匀抽取的 256 行均值作为中心向量，估分时加回中心项。其余模型使用零中心。

令原始权重为 `w + c`，其中 `c` 为存储的中心向量，输入为 `x`。筛选阶段用带尺度的整数向量 `x + dx` 和 `w + dw` 估分。直接按双精度累计实际残差平方和。由柯西不等式，点积误差至多为

```text
||dx|| · ||w|| + (||x|| + ||dx||) · ||dw||
```

- 有符号码范围为 ±127，移位后的无符号码为 1 到 255。宽度最多 1024，乘加的绝对值上界 33,162,240 在 int32 范围内。扣除偏移后最大绝对值 16,516,096，可精确转换成 FP32。
- 对中心、中心化权重、偏差及输入要求有限且绝对值至多 65,536，原始权重因加回中心最多约 131,072。点积、各分项以及界的计算均远小于 FP32 溢出阈值。每条 FP32 累加链最多 128 次 FMA、八次横向加和及一次偏差相加，按 `γ(n) = nu/(1-nu)`、`u = 2^-24`，单链相对绝对积和的误差系数小于 0.000009。原始点积、中心项和估分舍入留出 `0.0001 · (||x|| · (||w|| + ||c||) + |bias|)`，残差界再扩大 0.1% 覆盖范数转换和边界计算舍入，额外加 `1e-20` 覆盖极小量。极小量余量适用于本实现的截断范围和向量长度。
- 只有上界严格小于该工作线程已经精算出的分数时才能跳过。候选用原始权重、相同八路 FMA 累加和横向顺序计算。列按递增顺序扫描，各分块也按列序合并，同分时保留最小 ID。Marian 最后一列只参与索引有效性检查，不能作为候选。取消时仍走原有批次失败重试与各会话独立回滚。

## 复测

从仓库根目录运行。先按 CommunityCpu 的 `build.ps1`、`translation.py` 和 `tuning.py` 准备 e95b784 的原始 Runner、模型、CT2 转换、乱序输入和各轮 command.json。脚本默认读取 `G:/community-cpu-1227`，可用 `--lab` 指向另一套本机记录。记录中的模型、解释器与基线二进制路径必须仍然可用。驱动复制到输出目录，只替换适配器选择和日志名称。

```powershell
$r = "benchmarks/Translation.Cpu/round10"
$out = "G:/mt10/reproduction"
python -B "$r/replay.py" $out
python -B "$r/replay.py" $out --mode verify
python -B "$r/check_dispatch.py" $out
```

`check_dispatch.py` 单独使用逻辑核 8、10，在同一份 DLL 上启用 JIT 诊断，再关闭 AVX-VNNI 复测。三款模型启用时都在 Candidates 方法中观察到 VPDPBUSD，关闭后都走回退路径。每种配置各 8 句，生成 ID 和译文与正式回放一致，模型关闭后预算归零。

```powershell
$models = "G:/models/maomi-bench"
$assets = "F:/workspace/maomi_llm/artifacts/model-research"
dotnet run --project tests/Maomi.LLM.Runtime.Tests -c Release -- --suite translation --fixtures tests/fixtures
dotnet run --project tests/Maomi.LLM.RealModel.Tests -c Release -- --suite translation --models $models --assets $assets
dotnet run --project tests/Maomi.LLM.M2M100.Tests -c Release -- --parallel
dotnet run --project tests/Maomi.LLM.M2M100.Tests -c Release -- --filtered "$models/small100/model.safetensors"
dotnet run --project tests/Maomi.LLM.M2M100.Tests -c Release -- --filtered "$models/m2m100-418m/maomi-m2m100-f32/model.safetensors"
```

Runtime 翻译组 10/10，通过 Marian 真实模型、M2M100 投影与两款多语模型的并发、取消、强制 EOS、重试和卸载检查。两个翻译模块在 .NET 8、9、10、11 上编译通过。
