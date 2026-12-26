# Encoders 与 JevEmbed 的 CPU 专项验证

Windows x64，i5-13600KF，.NET SDK 11.0.100，运行时 11.0.0。这里是针对算子和数值的验证，进程限制在逻辑处理器 10（掩码 `0x400`），包括并发正确性测试。线上容量和主框架速度应使用四核独占的逐请求记录。[构建及参考文件摘要](encoder-checks/receipts.json) 和 [原始权重清单](results/assets.json) 可定位输入。

## 默认行为和选择快速路径

Encoders 的五个模型继续用原适配器。默认在多核预算下允许大矩阵按输出通道借用空闲名额，单次操作含调用者最多四个名额。投影达到 1,048,576 次乘加才尝试拆分，注意力从 32 个查询位置起按完整头拆分。借用期间保持映射、常量和工作区有效，退出前汇合。排队中的其它任务优先。

* 两个多语模型的 Unigram 分词在根和空格标记节点各用一张 65,536 个整数的表。每模型额外 512 KiB，未缓存文本。其余前缀保留原来的稀疏查找。特殊标记按首字符跳过普通片段。
* MPNet 从相对距离表取桶号，保留方向。向量化注意力一次计算四个键，保留原八路累加和水平规约次序。值向量按原键序做独立乘加。
* Granite 默认按四个输出行展开 BF16，每个并行工作者最多用 24 KiB 临时栈空间。末层只计算 CLS 查询，K/V 保留完整序列和局部窗口。请求隐藏层观测时仍计算全部行。
* JevEmbed 的 KaLM 继续计算所有非因果位置并做均值池化。Qwen3 末层在完整 K/V 上只投影最后一个查询，RoPE 使用原始末位置，维持 EOS、因果掩码和两次归一化。观测请求仍走完整位置。单行 AVX2/FMA 投影一次推进八个独立输出。
* JevEmbed 的嵌入资源 `unicode-categories.json` 在 Windows 自动转换行尾后会触发摘要错误。新增 LF 规则。工作树的原始文件应为 37,583 字节，SHA-256 为 `bb81774dfc7e7a5df9ac8796c2a7b6a7b760a0fee4dba39deb913ee45cb7c673`。本次比较先恢复了 Git 的原始 LF 字节，未降低校验门槛。

Encoders 需要显式设置 `AllowFp32Accumulation` 才启用常驻 FP32 重排、向量化 GELU、残差和归一化。快速路径仍以双精度累加归一化统计量。非 MPNet 模型的全局双向注意力在 32 词元起按 16 键和 6 查询的块计算，尾块多余位置填负无穷，只在有效键上累加值。MPNet 的距离偏置、Granite 的局部窗口和末层 CLS 走专用路径。还需要 AVX2 和 FMA，关闭 FMA 时自动回落。举例使用多语 E5 查询角色，传原文即可。

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding.Encoders;
using Maomi.LLM.Runtime.Models.Embedding.MultilingualE5;

var loader = new ModelLoader(new() {
    MaxControlledBytes = 2L << 30, MaxCpuConcurrency = 4,
    CpuKernels = new() { AllowFp32Accumulation = true }
}, adapters: new ModelAdapterRegistry(MultilingualE5EmbeddingRuntime.Adapter));
using var scheduler = loader.CpuScheduler;
using var model = loader.Load("G:/models/maomi-bench/multilingual-e5-small");
using var session = model.CreateMultilingualE5EmbeddingSession(new() { Role = EncoderTextRole.Query });
var result = session.Run("如何找回账号？");
```

重排使用 `[输出通道组, 输入通道, 组内16个输出]`。每个张量切片只在第一次使用时打包，发布前检查取消，未完成的数组不会被其它会话读取。完成的切片与模型常量共用生命周期。只重排预先列举的层内矩阵，计算的数组载荷如下，不含对象头、映射权重、会话或分词器。这里沿用各冻结模型原有的 384 MiB 常量预留，工作集仍需实测。

[逐模型常量核查](encoder-checks/panels.json) 在独立测试程序中记录第一次前向发布的每块数组。12 层模型的最坏数组载荷为 `12 × 4 × (4h² + k·h·i)` 字节，其中 `h` 是隐藏维数，`i` 是中间维数，`k` 是每层重排的 FFN 矩阵数。四个方阵对应 Q/K/V 和输出。多语 E5、MiniLM 重排上下投影。Granite 的 Wi 包含上投影和门控两个切片，BF16 直接展开成 FP32，另有下投影。MPNet 和 Nomic 仅重排上投影，保留下投影及 Nomic 独立门矩阵的权重映射。所有切片实际发布数量和字节数均达到理论上限且与之相符。

| 模型 | h / i / k | 数组数 | 最大载荷 MiB | 分词 JSON MiB | 构造期间分配 MiB | 估算剩余 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 多语 E5 | 384 / 1536 / 2 | 72 | 81 | 16.29 | 116.96 | 169.75 |
| 多语 MiniLM | 384 / 1536 / 2 | 72 | 81 | 8.66 | 68.71 | 225.63 |
| Granite | 384 / 1536 / 3 | 84 | 108 | 3.42 | 17.33 | 255.25 |
| MPNet | 768 / 3072 / 1 | 60 | 216 | 0.44 | 3.58 | 163.97 |
| Nomic | 768 / 3072 / 1 | 60 | 216 | 0.68 | 2.08 | 165.24 |

估算剩余从 384 MiB 扣除数组载荷、每个 FP32 数组约 24 字节的 x64 对象头、分词 JSON 字节数和 `EncoderConstants` 构造函数体在当前线程累计分配的托管字节数。构造期间分配包括分词器、索引表及部分临时对象。该估算用于核查常量预留，未计入其它元数据、复用池的既有对象、操作工作区、映射和取消后尚未回收的数组，不能据此推断进程峰值。

## 多语 E5 固定词元 ID

[测试脚本](encoder-checks/fixed_ids.py) 由 [独立入口](encoder-checks/FixedIds.cs.in) 和两份源码生成独立的 .NET 11 基准程序。两者使用相同的 Runtime 和 Embedding 契约 DLL。只在生成目录中替换分词调用，把参考的真实 ID 序列复制到原工作区。计时从 `EncoderMath.Forward` 入口到返回，含均值池化和 L2 归一化。PyTorch 2.8.0+cpu、Transformers 5.27.0 走 FP32 eager，使用相同未填充 ID 和全 1 注意力掩码，不启用隐藏层钩子，计时包含模型调用、均值池化和 L2。三方均排除模型加载、分词、输入准备、返回向量序列化及首次重排。

进程限单逻辑 CPU，三轮轮换执行顺序，各轮采用同一组按种子打乱的 29 条输入，各实现各轮先预热 3 条。旧版和快速版每轮新建进程，PyTorch 在脚本进程内重用模型。下表为[逐请求记录](encoder-checks/fixed-ids.csv)的中位数。最长两条是恰好满长和截断样例，截断后 ID 相同，长文本结果只代表这一组 ID。工作站同时运行其它任务，数据仅供分析跳过分词后的模型计算开销。

| 输入 | 每种实现样本数 | b1ff39d 毫秒 | 快速路径毫秒 | PyTorch 毫秒 |
| --- | ---: | ---: | ---: | ---: |
| 2–36 词元 | 81 | 12.1484 | 7.9817 | 11.4314 |
| 其中 query-mode，11 词元 | 3 | 10.2405 | 7.0248 | 11.3047 |
| 512 词元 | 6 | 913.1171 | 234.4553 | 257.0030 |

[数值和计时汇总](encoder-checks/fixed-ids.json) 中，快速版相对旧版的最大绝对误差为 1.15484e-7，平均绝对误差 1.73942e-8，最小余弦 0.9999999999997156。相对本次 PyTorch 以及既有双线程参考，最大绝对误差均为 1.22935e-7，最小余弦均为 0.9999999999997016。每种实现各自三轮输出逐位一致，8 个查询对 8 个文档的完整排序均与参考一致。CSV 的 ID 和向量哈希分别按小端 int32 和 FP32 计算。

## 数值结果

Encoders 每个模型使用已有 29 条独立参考，检查词元、截断、层内采样、单位范数、向量和 8 个查询对 8 份文档的完整精确排序。下表为 JIT 各模型最坏误差。两种路径的全部 40 个排序都与各自参考一致，每个模型 Recall@1 为 8/8。快速路径的全模型最小余弦为 0.9999999999966654。这里的 8×8 仅作算子回归，站点样例和实际检索评估另计。

| 模型 | 默认最大向量分量误差 | 显式快速路径最大向量分量误差 | 快速路径最大隐藏层采样误差 |
| --- | ---: | ---: | ---: |
| 多语 MiniLM | 1.0431e-07 | 1.2480e-07 | 5.7220e-06 |
| MPNet | 1.2666e-07 | 1.6869e-07 | 1.8477e-06 |
| 多语 E5 | 7.8231e-08 | 1.2293e-07 | 3.3379e-06 |
| Nomic | 2.6822e-07 | 8.6427e-07 | 2.4796e-05 |
| Granite | 1.1921e-07 | 2.9802e-07 | 2.3651e-04 |

[默认](encoder-checks/quality-false.json)、[快速](encoder-checks/quality-true.json)、[请求快速但禁用 FMA](encoder-checks/quality-fmaoff.json)、[标量回退](encoder-checks/quality-scalar.json)、[Native AOT 快速](encoder-checks/aot-enc.json) 均通过。快速 JIT 和 AOT 两次还各自验证 5 × 267 条分词边界、共享预算、并发首次使用、一个请求取消后的独立完成与重试、等待超时、关闭、拒绝和资源清零。Granite 额外检查两条最长记录在 CLS 和观测模式输出逐项相等。见 [JIT 日志](encoder-checks/quality-true.txt) 和 [AOT 日志](encoder-checks/aot-enc.txt)。

JevEmbed 使用固定导出 F32 GGUF 及同源官方向量和隐藏状态。JIT FMA [全套 132 项](encoder-checks/jev-all.json) 覆盖 87 个分词用例、24 个完整向量用例，以及资源、取消、负例和内核测试。对两个参考分别计算分量绝对误差并取最大值，KaLM 为 6.594e-7，Qwen3 为 4.732e-7。另有 [禁用 FMA](encoder-checks/jev-fmaoff.json)、[标量](encoder-checks/jev-scalar.json) 和 [Native AOT](encoder-checks/aot-jev.json) 各 25 项冒烟测试。测试时显式请求 FMA 用 `--mode fma`，原来的 `--mode auto` 保留原测试语义，禁用 FMA。

[1,024 个总词元](encoder-checks/jev-long.json) 两个模型均通过。最大分量误差为 KaLM 7.451e-8、Qwen3 1.275e-6，最小余弦为 0.999999999944。Qwen3 的末层隐藏状态最大偏差约 6.943e-4，低于原有 1e-3 门槛。该样本还验证了正常末查询优化与完整观测路径的最终向量逐项相等。

## 探索记录与反汇编

[开发探针](encoder-checks/development.csv) 使用单会话 `Run(string.Join(' ', Enumerable.Repeat("a", repeat_a)))`，记录预热序号 0 和后三次重复。输入固定以分离长度影响，未缓存向量。工作站有其它任务，开发探针不参与正式吞吐和跨引擎倍数计算。每组保留实测总词元数，分配为进程托管分配增量，工作集为进程采样值。早期版本没有提交，精确构建仅在本地 `artifacts/enc-run` 保留。

* `base` 为 b1ff39d。`v1` 增加分词、同序注意力和 Granite CLS，5 × 4 个长度的输出与基线逐位一致。`v2` 再引入重排，尚未加入快速 GELU。MPNet 128 词元的中位时间从 312.20 降至 265.65 毫秒，多语 E5 的同档从 133.89 增至 147.90 毫秒。因首次打包和部分长度的代价，重排仅显式启用。
* `jev-base` 与 `jev-v3` 均用 GGUF。两种模型各四个长度的向量与基线逐位一致。Qwen3 127 词元的中位时间约 1,060 与 1,059 毫秒，不能据此声称长文有可测加速。KaLM 的 7 词元档也有明显波动，未引入额外常驻副本。
* .NET 11 关闭分层编译并用 `DOTNET_JitDisasm` 采样。[Encoders](encoder-checks/encoder.asm.txt) 的 `Four`、`Six` 内循环分别生成 4、12 条向量 FMA 指令，`Weighted` 仍是分离的乘和加。[JevEmbed](encoder-checks/jev.asm.txt) 的 `SingleRow` 使用 8 条向量 FMA，水平规约仍有栈读写。关闭反汇编后再做正式计时。复查时对相应 JIT 命令设置 `DOTNET_JitStdOutFile` 为新文件，`DOTNET_JitDisasm` 分别设置为 `*EncoderAttention:Four *EncoderAttention:Weighted *PackedProjection:Six *BertPackedAttention:Normalize` 和 `*JevEmbedProjection:SingleRow *JevPanel:Tile*`。

## 复跑

从仓库根目录执行。使用既有 [Encoders 参考构建说明](../../tools/embedding-community/README.md) 和 [JevEmbed 参考工具](../../tools/model-eval/jevembed_reference.py) 对应的不可变数据。JevEmbed 的 GGUF 和参考目录位于每个模型的 `maomi` 子目录。以下路径为本机实测使用的目录，可切换到同摘要副本。

```powershell
$root = 'G:/models/maomi-bench'
$reference = 'F:/workspace/maomi_llm/artifacts/embedding-community-current-20261209/qualified-final/reference'
$audit = 'F:/workspace/maomi_llm/artifacts/embedding-family-split/jevembed-tokenizer-audit-goldens.json'
$out = 'artifacts/enc-run/recheck'
$enc = 'Maomi.LLM.Embedding.Community.Tests'
$jev = 'Maomi.LLM.JevEmbed.Tests'
$env:DOTNET_PROCESSOR_COUNT = '1'
$env:DOTNET_TieredCompilation = '0'
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x400
foreach ($project in @($enc, $jev)) {
    dotnet build "tests/$project" -m:1 -c Release -o "$out/$project"
    dotnet publish "tests/$project" -m:1 -c Release -r win-x64 -p:PublishAot=true -p:IlcInstructionSet=avx2 --artifacts-path "$out/build" -o "$out/native/$project"
}
dotnet "$out/$enc/$enc.dll" --root $root --reference $reference --suite quality --mode auto --fma auto --packed false --json "$out/default.json"
dotnet "$out/$enc/$enc.dll" --root $root --reference $reference --suite all --mode auto --fma auto --packed true --json "$out/packed.json"
dotnet "$out/$enc/$enc.dll" --root $root --reference $reference --suite quality --mode auto --fma disabled --packed true --json "$out/fmaoff.json"
dotnet "$out/$enc/$enc.dll" --root $root --reference $reference --suite quality --mode scalar --fma disabled --packed true --json "$out/scalar.json"
dotnet "$out/$jev/$jev.dll" --model-root $root --suite smoke --mode scalar --json "$out/jev-scalar.json"
dotnet "$out/$jev/$jev.dll" --model-root $root --audit $audit --suite all --mode fma --json "$out/jev-all.json"
dotnet "$out/$jev/$jev.dll" --model-root $root --suite long --case boundary1024 --mode fma --json "$out/jev-long.json"
dotnet "$out/$jev/$jev.dll" --model-root $root --suite smoke --mode auto --json "$out/jev-fmaoff.json"
& "$out/native/$enc/$enc.exe" --root $root --reference $reference --suite all --mode auto --fma auto --packed true --json "$out/aot-enc.json"
& "$out/native/$jev/$jev.exe" --model-root $root --suite smoke --mode fma --json "$out/aot-jev.json"
```

复跑固定 ID 与重排检查时沿用上面的变量，`--base` 指向 b1ff39d 的只读源码目录。脚本校验参考、权重和配置文件摘要，生成的独立工程在 `artifacts/enc-run/fixed-id`。加 `--audit-only` 可单独核查数组，无需 PyTorch。

```powershell
$py = 'F:/workspace/maomi_llm/artifacts/embedding-community-current-20261209/reference-venv/Scripts/python.exe'
& $py benchmarks/Embedding.Cpu/encoder-checks/fixed_ids.py --base G:/maomi-embedding-base --models $root --refs $reference --dlls "$out/$enc" --out "$out/fixed-id"
```

## 本地 NuGet 独立消费

[项目模板](encoder-checks/PackageConsumer.csproj.in) 仅引用两个实现包，由 NuGet 解析 Runtime 和 Embedding 契约包。[消费代码](encoder-checks/PackageConsumer.cs.in) 在 .NET 8.0.30、9.0.19、10.0.11、11.0.0 分别运行。四个本地包在四个 TFM 的 16 个 DLL 均逐字节匹配输出目录。每个目标运行五个带查询角色的 Encoders、两个 JevEmbed 原始 Safetensors 和两个 JevEmbed F32 GGUF。每个配置一条固定样例，独立参考检查词元数、截断、维数、余弦、范数和分量误差。[36 条结果](encoder-checks/packages.csv) 的最大绝对误差为 3.242e-7，最小余弦为 0.999999999996058。所有包只作本地验证，版本号只对应本次隔离构建。

沿用上面的 `$root`、`$reference`。本机 SDK 对旧框架需要额外的引用程序集，第二个本地源为已缓存的 SDK 目标包。只给出新打包的四个 Maomi 包时，首次隔离还原会出现 NU1101。

```powershell
$base = 'artifacts/enc-run/package-recheck'
$source = 'benchmarks/Embedding.Cpu/encoder-checks'
$probe = "$base/consumer"
foreach ($p in @('Maomi.LLM.Runtime','Maomi.LLM.Runtime.Embedding','Maomi.LLM.Runtime.Embedding.Encoders','Maomi.LLM.Runtime.Embedding.JevEmbed')) {
    dotnet pack "src/$p" -m:1 -c Release -p:MaomiPackageVersion=0.1.5-enc-check -p:NuGetAudit=false --artifacts-path "$base/matrix" -o "$base/nuget"
}
New-Item -ItemType Directory -Force -Path $probe | Out-Null
Copy-Item -LiteralPath "$source/PackageConsumer.cs.in" -Destination "$probe/Program.cs"
Copy-Item -LiteralPath "$source/PackageConsumer.csproj.in" -Destination "$probe/PackageConsumer.csproj"
$feed = (Resolve-Path "$base/nuget").Path
dotnet restore $probe --source $feed --source G:/.nuget/packages --packages "$base/packages" -p:NuGetAudit=false -m:1
dotnet build $probe --no-restore -m:1 -c Release
foreach ($tfm in @('net8.0','net9.0','net10.0','net11.0')) {
    dotnet "$probe/bin/Release/$tfm/PackageConsumer.dll" $root $reference
}
```
