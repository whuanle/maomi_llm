# JevEmbed 第二十轮 CPU 优化

本轮将 AVX2 注意力打包门槛由 12 个词元降到 4 个，覆盖 KaLM Mini 和 Qwen3 0.6B 的短问。100 问的端到端耗时中位数分别降低 0.89% 和 0.93%。两款模型都是三次对照中有两次更快。Qwen3 的 P95 上升 3.27%，仍需关注尾延迟。

## 四核真实模型对照

基线为 `c357a2e`。Windows x64、i5-13600KF、.NET 11 Release，关闭分层编译，固定逻辑核 0、2、4、6。两版使用相同的原始 Safetensors、按需 INT8 适配器和 FP32 FMA 选项。每次在独立进程内用四个会话运行，单次请求一条，最多八条在途。两个不同的短问按第一、第二、第一的顺序预热，正式计时包含分词、推理、归一化和结果构建，排除加载和预热。短问不触发 INT8 前馈计算。每轮交换新旧顺序，分别取各版中位数后比较。P95 从模拟提交算到完成，包含排队。

| 模型 | 输入 | 基线 → 本轮，秒 | 耗时变化 | CPU 时间变化 | P95，毫秒 |
|---|---|---:|---:|---:|---:|
| KaLM Mini | 100 问 | 2.9030 → 2.8771 | −0.89% | −1.63% | 285.15 → 275.60 |
| Qwen3 0.6B | 100 问 | 3.6130 → 3.5795 | −0.93% | −0.78% | 344.70 → 355.97 |
| KaLM Mini | 32 段文档 | 5.8572 → 5.6467 | −3.59% | 0.00% | 1,902.60 → 1,904.68 |
| Qwen3 0.6B | 32 段文档 | 8.9606 → 8.9062 | −0.61% | +0.81% | 2,942.85 → 2,992.31 |

[三轮汇总](summary.csv)、[逐轮数据](rounds.csv)、[配对变化](paired.csv)和[原始记录](records.zip)覆盖 100 问共 1,270 词元，32 段共 7,654 词元。KaLM 短问 P95 下降 3.35%，Qwen3 三轮 P95 变化为 +1.68%、+4.12%、−0.40%。工作站未锁频，三轮不足以证明小幅变化能够稳定复现。

[近上限长文](longdocs/summary.csv)共 3,921 词元，四篇同时处理。KaLM 由 3.0328 秒变为 3.0299 秒（−0.10%），CPU 时间增加 2.00%。Qwen3 由 4.9626 秒变为 4.9127 秒（−1.01%），CPU 时间减少 0.25%。文档计时含首次权重打包。常规文档和近上限长文都超过本次改动的长度范围，仅用于回归检查。

## 只测会改变路径的 47 问

从三种输入顺序分别筛出 47 个长度 6～11 的问题，保留相对顺序，共 436 词元。每种顺序跑两次，第二次交换版本先后。六次配对各启动独立进程。[逐轮数据](queries.csv)和[请求时序](queries.zip)与完整 100 问分开统计。两款模型各有五组耗时降低。

| 模型 | 基线 → 本轮，秒 | 耗时变化 | CPU 时间变化 | P95，毫秒 | P95 变化 |
|---|---:|---:|---:|---:|---:|
| KaLM Mini | 1.1982 → 1.1691 | −2.43% | −1.68% | 222.63 → 215.59 | −3.16% |
| Qwen3 0.6B | 1.4962 → 1.4706 | −1.71% | −3.53% | 289.71 → 281.67 | −2.77% |

专项测试的 P95 与完整测试对应不同请求集合，不能用其中一组代替另一组。Qwen3 在 47 问中有两组 P95 上升，完整 100 问的 P95 中位数也有上升。

## 怎么选择计算路径

[基线分层计时](profile.csv)以单个会话绑定逻辑核 4，选取 6、11、16、23 词元的真实短问，每个模型的每条输入各运行一次，共记录 208 次层执行。七个投影合计占 KaLM 层内时间的 94.50%，Qwen3 的 92.86%。先在临时构建中试了四种下一组权重预取方式。每轮各模型取 36 个短问，调换先后跑两轮，未观察到稳定收益，未保留预取指令。

注意力在上述四条短问中分别占 4.51% 和 5.39%。6 词元时占比达到 7.69% 和 7.59%。这里计入分头、旋转位置编码和注意力，含少量计时开销。[新版同口径记录](after/profile.csv)仅用于诊断。基线两款模型的 6 词元样本、新版 KaLM 的 23 词元样本各有一层超过整条注意力时间的一半，因此不按这组占比估计加速幅度。正式整机对照使用未插桩的构建。

原来从 12 个词元开始，AVX2 路径才将每四个键重排为一组，供同组查询头复用。现在[分派逻辑](../../../src/Maomi.LLM.Runtime.Embedding.JevEmbed/JevEmbedModel.cs)把这一步提前到 4 个词元。每个 FP64 向量并行累加四个点积，保留单个点积的维度顺序、指数的 FP32 舍入和 V 的累加顺序。剩余不足四个键沿用逐行处理。直接使用会话内原有的 K 工作区，没有新增常驻权重或工作区。

1～3 词元及非 AVX2 后端保留原路径。并行计算仍要求至少 12 个查询。Qwen3 末层只有一个有效查询时，仍能使用完整的可见前缀。合批按每条输入的实际长度决定如何处理注意力，彼此独立。未改变 INT8 投影门槛、长文分块、加载选项和索引格式。

## 单核注意力

[探针](probe/Program.cs)在同一新版程序集内直接对照原来的逐行计算和现在的打包计算。合成输入固定随机种子，覆盖 KaLM 的 14 个查询头、2 个 KV 头、64 维，以及 Qwen3 的 16 个查询头、8 个 KV 头、128 维。Qwen3 分别测全查询与末层单查询。每次计时前还原 K，计时包含有限值检查和相应的打包成本。每条路径预热一组，测六组，顺序交错。每组的平均调用时间取六组中位数。

| 路径 | 6 词元，微秒 | 8 词元，微秒 | 11 词元，微秒 |
|---|---:|---:|---:|
| KaLM | 66.4 → 32.7 | 115.0 → 35.1 | 216.3 → 106.0 |
| Qwen3 | 93.5 → 39.1 | 153.5 → 54.3 | 274.8 → 103.5 |
| Qwen3 末层 | 29.7 → 13.7 | 35.3 → 12.1 | 47.7 → 23.2 |

[24 种形状](attention-summary.csv)的注意力耗时中位数降低 44.45%～69.51%。[288 组记录](attention.csv)各自保存组内最后一次输出的摘要，相同形状全部一致。这里未计投影、分词和排队。

## 一致性与回归

[注意力回归测试](../../../tests/Maomi.LLM.JevEmbed.Tests/GqaTests.cs)覆盖两种模型的 1～31 个词元，对照未打包路径逐位检查结果。另检查 Qwen3 因果末查询、输出前后哨兵、预取消、非有限值拒绝、显式标量模式和禁用 FMA 后的 AVX2 路径。

- 常规测试 1,584 个、专项测试 1,128 个向量均与第十四轮同配置的向量摘要一致。长文 48 个向量在同模型各轮间逐字节一致，整体摘要匹配第十九轮。总数含各次重复和新旧版本。
- [测试归档](regression.zip)汇总 345 项 JevEmbed、343 项 Runtime 和 208 项 CoreOnly 检查，另含本地包消费者、Web、缺少 AVX-VNNI 时拒绝 INT8 的结果。[共享测试](sharing.json)验证 .NET 8～11 的相应行为，含 .NET 11 两进程使用同一缓存。
- 映射 INT8 的 39 条查询摘要匹配第十四轮参考。分别核对 FP32 与映射 INT8 各自的[长文与双语检索记录](extra.json)，与上一轮相同。未重新评估检索召回率，未复测 Linux、NativeAOT、长期负载或全解决方案。

### 构建核对

计时版与打包前重建的 .NET 11 JevEmbed DLL 原始 SHA-256 不同。[PE 对照脚本](Compare-Assemblies.ps1)读取两份文件的头部、元数据与调试目录，确定 COFF 时间戳、模块 ID、调试时间戳、CodeView GUID 与 PDB 校验值的位置。差异仅限这五处共 72 字节。将内存副本中的五处字段置零后，两份完整映像的 SHA-256 一致，方法代码相同。[构建记录](builds.json)包含两份原始摘要、偏移和对照结果。归档复核关联计时记录、对照结果和本地包测试的摘要。若保留两份 DLL，可在 PowerShell 7.5 及以上版本重新执行 `./Compare-Assemblies.ps1 -Timed $new -Packaged $packaged`，其中 `$packaged` 指向本地包解压后的 net11.0 JevEmbed DLL。

## 复现

在仓库根目录用 Python 3.11 及以上版本的标准库复核归档，无需模型或原文。

```powershell
$r = "benchmarks/Embedding.Cpu/round20"
python -B -S "$r/verify.py"
```

重跑需要[第十四轮的模型、语料与 Python 依赖](../round14/README.md#回归和复现)、支持 AVX-VNNI 的 CPU 以及 .NET 11 SDK。确认亲和性掩码适用本机。分别从 `c357a2e` 和当前版本的 Release 构建保留 net11.0 的 `Maomi.LLM.Runtime.Embedding.JevEmbed.dll`，将两份文件路径分别赋给 `$base` 和 `$new`，使用新目录。

```powershell
$env:EMBED_LAB = "G:/embed-lab"
$env:DOTNET_TieredCompilation = "0"
$env:DOTNET_PROCESSOR_COUNT = "4"
$env:MAOMI_BENCH_JEV_INT8 = "1"
$work = "artifacts/r20-replay"
$out = "$work/report"
$models = "$env:EMBED_LAB/models"
$driver = "$r/../round14/driver/bin/Release/net11.0"
dotnet build "$r/../round14/driver" -c Release
dotnet build "$r/probe" -c Release
python -B "$r/../round14/measure.py" --prepare --source "$work/inputs"
python -B "$r/../round12/longdocs.py" --base $base --new $new --driver $driver --output "$out/longdocs"
python -B "$r/../round15/compare.py" --run --base $base --new $new --source "$work/inputs" --models $models --work "$work/run"
python -B "$r/../round15/compare.py" --collect --work "$work/run" --output $out
python -B "$r/queries.py" --app "$work/run/app" --source "$work/inputs" --models $models --output $out
$process = Get-Process -Id $PID
$oldMask = $process.ProcessorAffinity
try {
    $process.ProcessorAffinity = 0x10
    dotnet "$r/probe/bin/Release/net11.0/Maomi.LLM.JevEmbed.Tests.dll" > "$out/attention.csv"
} finally {
    $process.ProcessorAffinity = $oldMask
}
```

新版的分层计时可以直接在当前工作树运行。若要复现基线的分层计时，将本轮 `short_profile.py` 放到 `c357a2e` 工作树下同一相对路径，在该树根目录运行以下命令，令 `$inputs` 指向上一步准备的输入目录的绝对路径。插桩只在临时副本中生效。

```powershell
New-Item -ItemType Directory artifacts -Force | Out-Null
python -B "$r/short_profile.py" --run --models $models --source $inputs --output artifacts/r20-profile
```
