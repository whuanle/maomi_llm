# 决策模型 CPU 回归与 JevOS Q8_0 的 INT8 激活

JevOS v4、v5 在原 Q8_0 权重上按需打包，100 题三轮的 P50 分别下降 54.73% 和 53.41%。主要收益来自把五个大投影改成整数点积。对于常驻服务，额外保存 472.5 MiB 的权重面板可缩短部分请求，但交替复测中收益有波动。

## 调用方式

```csharp
using Maomi.LLM.Runtime.Models.Jev.JevOS;

using var model = JevOsRuntime.LoadWithInt8Activations(
    @"G:\models\maomi-bench\jevos-v4\jevos-v4-q8_0.gguf");
var result = model.Run("The store closes at six.", "Is the store open at seven in the evening?");
Console.WriteLine(result.YesProbability);
```

v5 使用 `Maomi.LLM.Runtime.Models.Jev.JevOS.V5` 和对应权重。要在加载时完成打包，传入 `prepackWeights: true`。命令行的 `decision --profile jevos-v4` 和 `jevos-v5` 支持 `--int8-activations true`，选择按需打包。INT8 需要 .NET 10 及以上版本、AVX2、FMA 和 AVX-VNNI。需要复现浮点激活概率时用 `JevOsRuntime.Load(path)`。

## 同机三轮实测

基线为 `fdae85e`，仅给测量程序增加加载和内存字段。Windows x64、i5-13600KF、.NET 11 Release，固定逻辑 CPU 2、4、6、8，四线程，关闭分层 JIT。使用[社区题单](COMMUNITY-100.md)，种子 20261222，JevBench 和 BoolQ 各 50 题，正负均衡。按 JevOS 的 token 数分五组，各 20 题。每种配置启动独立进程，另用三题预热，再按相同的三个随机顺序执行 300 次。表中单位为毫秒，P95 取第 285 个请求，正确数只计 100 道不同的题。

| 模型和执行方式 | 旧 P50 | 新 P50 | 降幅 | 旧 P95 | 新 P95 | 321–511 tokens 新 P50 | 正确数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v4 Q8 按需 | 278.75 | 126.19 | 54.73% | 878.15 | 410.21 | 369.95 | 89 |
| v4 Q8 预打包 | 278.75 | 124.81 | 55.22% | 878.15 | 415.09 | 357.36 | 89 |
| v5 Q8 按需 | 283.43 | 132.06 | 53.41% | 906.90 | 414.07 | 371.10 | 88 |
| v5 Q8 预打包 | 283.43 | 126.47 | 55.38% | 906.90 | 412.03 | 367.45 | 88 |
| v4 Q4_K_M，前后均用 INT8 | 166.41 | 159.86 | 3.94% | 531.61 | 512.26 | 453.35 | 88 |
| Verdict Small | 27.70 | 24.98 | 9.84% | 97.67 | 90.91 | 78.90 | 54 |
| Watt Flash 0.1 | 39.54 | 39.17 | 0.92% | 131.19 | 126.41 | 111.40 | 69 |

Q8 的旧值使用默认浮点激活。Q4 的浮点基线另测得 P50 279.54 毫秒，和本轮 INT8 比较降幅为 42.81%。每个模型按自身的 tokenizer 推理，Verdict 和 Watt 使用 `Choose` 的 No、Yes 两项，长度组沿用同一批题。测试期间其他核心有验证任务，较小的差值会受到整机负载影响。

### 同权重 llama.cpp

使用本机 llama-server 11239（`66e665c42`），CPU 四线程，禁用 GPU 和提示缓存。对照程序逐题验证 token ID、GGUF 文件及 SHA-256，要求每个请求的 `cache_n` 为零。Maomi 计时包括分词、调度和触发的重算，llama.cpp 采用服务端的 `prompt_ms`，HTTP 往返耗时单独记录。降幅按两组 P50 计算，胜次按题号和轮次配对。

| 模型 | Maomi INT8 P50 | llama.cpp P50 | 降幅 | Maomi P95 | llama.cpp P95 | Maomi 更快的请求数 |
|---|---:|---:|---:|---:|---:|---:|
| v4 Q8 按需 | 126.19 | 347.31 | 63.67% | 410.21 | 1033.93 | 300/300 |
| v5 Q8 按需 | 132.06 | 349.01 | 62.16% | 414.07 | 1028.61 | 292/300 |
| v4 Q4_K_M INT8 | 159.86 | 246.19 | 35.07% | 512.26 | 701.31 | 292/300 |

三个权重分别与 llama.cpp 逐题对照，阈值 0.5 下的判定均一致。

### 预打包的代价

| 方式 | 加载 ms | 首题 ms | 平均请求 ms | 私有内存 MiB | 峰值工作集 MiB |
|---|---:|---:|---:|---:|---:|
| v4 按需 | 183.53 | 160.66 | 170.54 | 92.60 | 623.01 |
| v4 预打包 | 353.59 | 105.94 | 167.87 | 570.30 | 1094.70 |
| v5 按需 | 175.63 | 172.19 | 178.94 | 93.07 | 622.94 |
| v5 预打包 | 368.06 | 109.01 | 171.43 | 570.17 | 1094.62 |

加载在读完整个文件并计算 SHA-256 后开始计时，操作系统文件缓存已热。首题取第一次预热。私有内存取正式测量结束时的进程值，峰值工作集还包含驻留的映射页。预打包时每个模型实例一次性构建 80 个矩阵，各会话共享，预算额外计入 472.5 MiB 数据和 16 KiB 管理开销。

另取原计划第一轮 100 题，两次按相反顺序运行四个 Q8 配置。v4 两次按需/预打包 P50 分别为 126.77/141.06 和 124.39/123.54，v5 为 128.97/128.48 和 130.57/125.49。短题的正式结果中，1–89 tokens 组 v4 从 50.75 降至 47.25，v5 从 50.82 降至 46.84。预打包更适合经常处理短题且能摊薄加载开销的常驻进程。

## 计算与精度

- Q8 的前 16 层在 Q、注意力输出、FFN 的 gate、up、down 上以 32 个通道为一组量化激活。每组保存 32 个有符号字节、浮点缩放和整数修正值。权重每字节翻转最高位，以 `-128 × sum(a)` 为累加初值，抵消 AVX-VNNI 无符号权重带来的偏移。一个内核处理 3 行 × 16 列，组间用 FP32 累加。K/V、最后一层和分类头保留浮点激活。实现分别在 [v4](../../src/Maomi.LLM.Runtime.Jev.JevOS/JevOsInt8Projection.cs) 和 [v5](../../src/Maomi.LLM.Runtime.Jev.JevOS.V5/JevOsInt8Projection.cs) 包中。
- Q8 的初次 Yes 概率落在闭区间 [0.44, 0.56] 时，使用完整输入和浮点激活重新计算，只重算批中命中的条目。重算绕过 INT8 提示头和前缀。区间取自实测误差，其他输入仍可能出现判定变化。Q4 的重算区间为 [0.475, 0.525]。
- Q4 为 INT8 独立缓存固定四个提示 token 的逐层归一化输入，额外预算约 408 KiB。Verdict 从 96 行开始分批并行执行残差和 LayerNorm，每批八行，保留各行 FP64 归约顺序。Watt 在末层注意力中只计算首行和问题段的查询结果，保留全部键和值。

### 交替复测

另按旧、新、新、旧的顺序，每次运行第一轮的 100 道题。Verdict 的 P50 从 27.61 降至 24.73 毫秒，配对时有 181/200 次更快。Q4 INT8 从 161.69 降至 158.37 毫秒，139/200 次更快。

Watt 首轮复测出现反向波动，又增加了新、旧、旧、新和旧、新、新、旧两组。三组旧版/新版 P50 分别为 38.60/41.39、38.87/38.68、39.86/38.67 毫秒。合计每版 600 次请求，平均耗时从 54.59 变为 53.51 毫秒，配对中有 349/600 次更快。汇总 P50 从 38.87 升至 39.14 毫秒，P95 从 134.64 降到 126.43 毫秒。考虑到两次汇总的平均值和 P95 都下降，保留末层裁剪。中位延迟的变化落在实测波动内。

### 概率变化和重算成本

v5 的 `boolq-1324` 和 `boolq-1212` 复算后概率分别为 0.541039 和 0.460021，三轮中位延迟从浮点的 177.14、192.84 毫秒升到 264.41、286.33 毫秒。概率差最大的 `boolq-3259` 从 0.448701 变为 0.395284，仍判为否。对需要按概率排序或使用自定义阈值的业务，应单独验证这些偏差。

按需和预打包的 Q8 输出概率逐题相同。下表比较各 INT8 路径与对应的浮点激活版本。三种模型各自的 161 条独立参考也逐条检查分词和判定。Q4 INT8、Verdict、Watt 与各自优化前版本的概率逐题相同。另用第一轮 100 题复验三个 JevOS 浮点入口，各题概率与基线相同。

| 模型 | 社区题概率平均绝对差 | 最大绝对差 | 判定变化 | 独立参考最大绝对差 | 独立参考判定变化 |
|---|---:|---:|---:|---:|---:|
| v4 Q8 | 0.001826 | 0.028149 | 0/100 | 0.023105 | 0/161 |
| v5 Q8 | 0.002237 | 0.053417 | 0/100 | 0.028540 | 0/161 |
| v4 Q4_K_M | 0.001761 | 0.016477 | 0/100 | 0.013973 | 0/161 |

七个包通过 .NET 8 至 11 构建。独立 NuGet 消费项目在 .NET 10 和 11 上验证两种 Q8 打包方式的概率，在 .NET 8 和 9 上验证显式请求 INT8 的拒绝行为。Windows x64 上，JIT 和 NativeAOT 合计通过 56 个决策 CLI 用例，社区决策测试通过 11,787 项检查。

## 复现

在仓库根目录使用[社区题单的生成步骤](COMMUNITY-100.md)，确保权重根目录下有与测量程序一致的子目录。按本机路径设置 llama-server。

```powershell
$bench = 'benchmarks/Maomi.LLM.Decision.Latency'
$questions = 'artifacts/decision-community-100/community-100.json'
$weights = 'G:/models/maomi-bench'
$out = 'artifacts/q8-results'
$server = 'artifacts/jevos-reference/llama/llama-server.exe'
dotnet build $bench -c Release --artifacts-path artifacts/q8-build -p:MaomiTargetFrameworks=net11.0
$dll = 'artifacts/q8-build/bin/Maomi.LLM.Decision.Latency/release/Maomi.LLM.Decision.Latency.dll'
python "$bench/measure.py" $dll $weights $out --questions $questions --threads 4 --models v4 v4-int8 v4-packed v5 v5-int8 v5-packed q4 q4-int8 verdict watt
python "$bench/llama.py" $server $weights $out --questions $questions --threads 4 --models v4 v5 q4
```

[逐请求数据](community-100-q8-int8.csv) 包含 300 行记录，`before`、`after` 和 `llama` 分别对应基线、本轮和外部参考，`_ms` 是毫秒，`_yes` 是 Yes 概率。测试入口见 [JevOS 测试说明](../../tests/Maomi.LLM.JevOS.Tests/README.md)。
