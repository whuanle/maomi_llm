# JevOS v4 Q4_K_M 的 AVX-VNNI 推理

在 i5-13600KF 的四个性能核上，启用 INT8 激活后，100 道社区题的 P50 从 268.58 降到 167.48 毫秒，比同题 llama.cpp 的参考值低 30.12%。INT8 会改变概率。需要复现默认浮点结果的调用方继续使用 `Load`。

## 使用

需要 .NET 10 或更高版本、AVX2、FMA、AVX-VNNI，以及允许这些指令的 CPU 配置。显式选择 INT8 时，缺少条件会抛出 `PlatformNotSupportedException`。

```csharp
using Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;

using var model = JevOsRuntime.LoadWithInt8Activations(@"G:\models\maomi-bench\jevos-v4\jevos-v4-q4_k_m.gguf");
var result = model.Run("The store closes at six.", "Is it open at seven in the evening?");
Console.WriteLine(result.YesProbability);
```

已加载的权重可以同时创建 `CreateJevOsSession()` 和 `CreateJevOsInt8Session()`。任务接口使用 `CreateJevOsInt8InferenceSession(runtime)`。命令行在 `decision --profile jevos-v4-q4` 后加入 `--int8-activations true`。Web 的现有模型 ID 使用默认精度。

## 基准结果

Windows x64，.NET 11 Release，固定逻辑 CPU 2、4、6、8，禁用分层 JIT。题单为 50 道 JevBench 和 50 道 BoolQ，每个长度组有 20 道不同问题。分别预热后按同样的三个随机顺序逐题执行，计时包含分词、调度和临界样本重算。默认和 INT8 均为本轮实测，llama.cpp 复用同机同权重的 [prompt_ms 参考记录](COMMUNITY-100.md)。以下为毫秒，P95 取排序后第 285 个请求。

| 统计 | 默认 Q4 | Q4 + INT8 | llama.cpp | INT8 相对 llama.cpp 延迟降幅 |
|---|---:|---:|---:|---:|
| P50 | 268.58 | 167.48 | 239.68 | 30.12% |
| P95 | 855.84 | 508.96 | 694.81 | 26.75% |
| 1–89 tokens P50 | 97.05 | 66.80 | 96.23 | 30.58% |
| 90–110 tokens P50 | 172.26 | 104.32 | 165.17 | 36.84% |
| 111–192 tokens P50 | 268.58 | 167.44 | 239.68 | 30.14% |
| 193–320 tokens P50 | 455.23 | 285.13 | 384.50 | 25.84% |
| 321–511 tokens P50 | 777.22 | 454.62 | 622.89 | 27.01% |

300 次调用的总耗时分别为默认 106.29 秒、INT8 64.60 秒、llama.cpp 90.92 秒。按题号和轮次配对后，INT8 有 297 次比 llama.cpp 更快。其余 3 次都是触发重算的 `boolq-2128`，这道 42 tokens 的题三轮中位延迟为 INT8 123.61 毫秒、默认 75.46 毫秒、llama.cpp 80.02 毫秒。

三者的二元判定相同，按题单标签各答对 88/100。INT8 相对默认的 Yes 概率平均绝对差 0.001761，最大 0.016477。默认路径的每条概率均与[上轮拆包记录](COMMUNITY-100-SPLIT.md)相同。

## 计算路径

30 道不同长度的题单独插桩，原版多行投影乘加约占进程 CPU 时间的 84.60%，面板解码约占 3.72%。最长组中，1536 宽投影的乘加占 52.79%。这些比例由各线程分段计时之和除以进程 CPU 时间估算，包含计时和抢占误差。

- [权重打包](../../src/Maomi.LLM.Runtime.Jev.JevOS.Q4/JevOsQ4Packing.cs) 将八列 Q4_K 的低、高半字节重排到 AVX2 向量，按每 32 个通道展开缩放系数和偏移。
- [激活量化](../../src/Maomi.LLM.Runtime.Jev.JevOS.Q4/JevOsActivations.cs) 以组内绝对值最大值除以 127 作为缩放系数。每组写入 32 个有符号字节、缩放系数和重建后的激活总和。用同一组量化值修正 Q4_K 偏移，避免将原始激活总和与整数点积混用。
- [投影](../../src/Maomi.LLM.Runtime.Jev.JevOS.Q4/JevOsInt8Projection.cs) 每次计算 3 行 × 16 列，复用输入广播，在 32 位整数中累加，再以 FP32 合并各组。前 16 层的 Q、注意力输出、门控、升维和 Q4_K 降维使用这条路径。K/V、Q6_K、最后一层和分类头保留原来的计算。
- [临界结果](../../src/Maomi.LLM.Runtime.Jev.JevOS.Q4/JevOsModel.cs) 在 INT8 的 Yes 概率落入闭区间 [0.475, 0.525] 时，按完整提示用原精度复算，批量请求仅重算命中的条目。区间是本轮依据观测偏差选择的经验值。临界请求会多执行一次前向计算，区间外仍可能发生判定变化。

## 独立参考和验证

161 条独立数值参考中，INT8 未重算时有一条翻转。样例 `emotion-1-2-0` 的参考概率为 0.503856，INT8 初值为 0.496048，复算后为 0.503858。最终 161 条判定均一致，平均概率绝对误差为 0.000837，最大为 0.013973，最大 logit 误差为 0.063481。默认路径的最大概率误差为 0.00000297，最大 logit 误差为 0.00001203。精度要求严格时应使用默认路径。

四个目标框架均通过构建和打包。Windows x64 的 .NET 10 与 11 独立 NuGet 消费者分别验证 15 道不同问题，概率与 .NET 11 正式记录一致。CLI 的 JIT 与 NativeAOT 分别验证普通样本、重算样本和两者合批。单线程与四线程、混合会话、批处理、前缀、取消恢复、资源归零和不支持指令时的拒绝行为见[测试说明](../../tests/Maomi.LLM.JevOS.Tests/README.md)。

## 复现

使用[社区题单](COMMUNITY-100.md)和相同权重，在仓库根目录执行以下命令。

```powershell
dotnet build benchmarks/Maomi.LLM.Decision.Latency -c Release --artifacts-path artifacts/decision-q4/build -p:MaomiTargetFrameworks=net11.0
python benchmarks/Maomi.LLM.Decision.Latency/measure.py artifacts/decision-q4/build/bin/Maomi.LLM.Decision.Latency/release/Maomi.LLM.Decision.Latency.dll G:/models/maomi-bench artifacts/decision-q4/repeat --questions artifacts/decision-community-100/community-100.json --threads 4 --models q4-int8 q4
```

在结果压缩包的解压根目录运行 `python -B artifacts/decision-q4/compare.py`，可从原始记录重新生成 `artifacts/decision-q4/results.csv` 与 `summary.json`。CSV 包含题号、轮次、token 数、重算标记、概率和三组耗时。`artifacts/decision-q4/verified` 存放最终实测，`artifacts/decision-q4/final` 中的早期 INT8 记录仅用于推导重算标记和验证重算后的概率。
