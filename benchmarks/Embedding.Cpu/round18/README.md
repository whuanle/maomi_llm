# JevEmbed 第十八轮，大模型文件校验预读

**当 Windows 服务有空闲 CPU、又希望缩短启动时间时，可开启 `EngineOptions.EnableModelReadAhead`。** 选项默认关闭。四核实测中，校验主文件节省约 182 至 263 毫秒，同时进程 CPU 时间增加约 6% 至 12%。对 CPU 已经饱和的主机，建议保留串行校验。

## 校验与加载

同一套 .NET 11 Release 程序仅切换预读选项。Windows x64、i5-13600KF，逻辑核 0、2、4、6，分层编译关闭。每一组交错先后顺序，独立进程测三轮取中位数。先校验 INT8 文件缓存，系统文件缓存可能已热。没有清空系统文件缓存或模拟冷盘。

| 主文件 SHA-256 | 串行 → 预读，毫秒 | 耗时变化 | 进程 CPU 时间，毫秒 | CPU 时间变化 |
|---|---:|---:|---:|---:|
| KaLM Mini | 1064.69 → 882.98 | −17.07% | 1046.88 → 1109.38 | +5.97% |
| Qwen3 0.6B | 1300.52 → 1037.60 | −20.22% | 1265.63 → 1421.88 | +12.35% |

12 个进程测 `VerifyModelIntegrity` 对已打开的原始 Safetensors 的处理。每次从第一个字节读到 EOF，核对长度、修改时间及主文件固定摘要，成功后文件位置归零。两款模型的校验托管分配中位数均为 273,464 → 274,272 字节。线程栈和系统同步对象的开销另计。

另用 36 个进程直接加载并运行一篇 262 词元文档，使用 [上轮输入和向量摘要](../round17/README.md)。这些配置通过适配器请求主文件校验。没有先额外调用一次校验接口。18 组配对中有 17 组加载时间缩短。Qwen3 FP32 第三轮从 1454 增至 1477 毫秒。

| 模型及模式 | 加载，毫秒 | 耗时变化 | 加载 CPU 时间变化 | 加载、创建会话与首篇合计，毫秒 |
|---|---:|---:|---:|---:|
| KaLM，Safetensors FP32 | 1223 → 1087 | −11.13% | +2.56% | 1806 → 1668 |
| KaLM，Safetensors 映射 INT8 | 1392 → 1220 | −12.41% | +6.67% | 1710 → 1514 |
| KaLM，GGUF 映射 INT8 | 1422 → 1209 | −14.96% | +8.79% | 1743 → 1515 |
| Qwen3，Safetensors FP32 | 1441 → 1260 | −12.59% | +5.56% | 2191 → 1988 |
| Qwen3，Safetensors 映射 INT8 | 1615 → 1360 | −15.76% | +11.00% | 2161 → 1872 |
| Qwen3，GGUF 映射 INT8 | 1619 → 1355 | −16.27% | +6.00% | 2125 → 1923 |

合计列逐轮求和后取中位数，排除进程启动、准备输入及结果摘要。未做短问预热。首篇本身的波动不能用于推断稳态吞吐。受控内存高水位保持一致。CPU 时间为进程内各线程的用时之和，可能高于实际经过的时间。见[逐进程记录](startup.jsonl)和[中位数汇总](startup.csv)，`lower` 表示三轮配对中新值较低的次数。

## 实现和边界

[Runtime 调用示例](../../../src/Maomi.LLM.Runtime/README.md#optional-read-ahead-for-full-file-sha-256-verification)展示独立校验。加载时只需在已有 `EngineOptions` 上开启选项，并将 `MaxCpuConcurrency` 设置为至少 2。原有 `ExpectedModelSha256` 或适配器校验要求仍决定是否进行完整校验。单独开启预读不会让未配置完整校验的模型自动获得校验。

[核心实现](../../../src/Maomi.LLM.Runtime/ModelIntegrity.cs)在 Windows 上处理至少 32 MiB 的主文件，要求进程可用逻辑处理器数大于 1。调用线程从原始文件句柄顺序读取，将现有 256 KiB 缓冲区分成两半。辅助线程依次将两块数据交给同一个 SHA-256 实例。每一块在处理完成前都不能被覆盖。调用结束前等待线程退出，失败或取消时也一样。

辅助线程在推理调度器外运行。同一份已加载的 Runtime 程序集同时只准一个校验使用预读，其他校验直接串行执行。小文件、伴随文件、独立 INT8 文件、复制模型镜像和非 Windows 路径保持原有方式。没有增加摘要缓存。

## 回归和复现

[回归记录](regression.zip)含 208 项 CoreOnly、343 项 Runtime 测试的汇总、345 项 JevEmbed 检查结果，以及本地包和 Web 日志。新增[完整性测试](../../../tests/Maomi.LLM.CoreOnly.Tests/ModelIntegrityTests.cs)覆盖占用时回退、尺寸阈值、尾部数据、短读、取消、线程中断、读取错误、重试和截断。相关套件额外重复 8 次。[包消费者](consumer/Program.cs)在 .NET 8 至 11 均显式开启预读，验证正确摘要和最后一字节被篡改时的拒绝行为。

计时进程的 36 次推理均与上轮相同模型和格式的向量摘要匹配。默认配置另复核 39 条查询、4 篇长文、56 条双语输入和多进程使用，见[补充记录](extra.json)及[共享文件验证](sharing.json)。未覆盖 Linux、NativeAOT、长期负载或全解决方案。

在仓库根目录用 Python 3.11 及以上版本的标准库复核归档。

```powershell
$r = "benchmarks/Embedding.Cpu/round18"
python -B -S "$r/verify.py"
```

重新计时需要[第十六轮准备的输入和 INT8 文件](../round16/README.md#正确性与复测)，另需固定的两份 GGUF。确认 CPU 掩码适用本机，使用新报告目录。包测试的 `$config` 指向包含本轮本地包的 NuGet 配置，使用独立包缓存。

```powershell
dotnet build "$r/probe" -c Release
python -B -S "$r/measure.py" --run --output artifacts/r18-replay --models G:/embed-lab/models --gguf G:/models/maomi-bench --cache artifacts/r16-replay/cache --inputs artifacts/r16-replay/inputs
dotnet run --project tests/Maomi.LLM.CoreOnly.Tests -c Release -- --fixtures tests/fixtures --suite community-primitives
dotnet build "$r/consumer" -c Release --configfile $config
foreach ($v in 8,9,10,11) {
    dotnet "$r/consumer/bin/Release/net$v.0/Consumer.dll"
}
```
