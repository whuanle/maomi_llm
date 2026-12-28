# 第二轮平台验证

2026-12-26，Windows x64、Intel Core i5-13600KF、.NET SDK 11.0.100。构建及运行限制在逻辑 CPU 10、12，每个模型单次运行只申请一个计算许可。以下验证覆盖真实权重的包消费、数值和资源释放，不用于比较延迟。

## 编译与本地 NuGet 消费

- Release 构建 `Maomi.LLM.Runtime`、`Maomi.LLM.Runtime.Embedding` 及 Bert、MiniLM、Encoders、JevEmbed 四个实现包，均包含 net8.0、net9.0、net10.0、net11.0。六包全部在本机打包，使用独立预发布版本 `0.1.5-embedr2.639338585497341806`。未发布到外部源。
- [独立消费工程](../../../tests/Maomi.LLM.Embedding.Packed.Tests/round2/platform.ps1)在仓库外生成，只直接引用四个实现包，用 NuGet 解析两个基础包。运行时和契约均无项目引用。使用独立还原目录，还原源为本次产出的目录和本机 SDK 依赖缓存。消费者四个框架构建为 0 警告、0 错误。
- 逐个比较 24 个 DLL 的包内内容、项目编译输出与消费工程输出，全部字节一致。两个 win-x64 Native AOT 构建的托管输入也各与 net11.0 六个 DLL 相同。[二进制摘要](../../../tests/Maomi.LLM.Embedding.Packed.Tests/round2/platform.sha256)含本轮六个本地包、24 个 DLL 和两个原生程序。另从 24 个 Portable PDB 读取源码摘要，核对仓库 `src` 下 143 个不同的本地文件，包含这四个模型包链接的 [PackedProjection](../../../src/Maomi.LLM.Runtime.Embedding.Shared/PackedProjection.cs)。[本地源文件摘要](../../../tests/Maomi.LLM.Embedding.Packed.Tests/round2/sources.sha256)按工作树实际字节计算，Git 换行转换会改变摘要。

## JIT 与 Native AOT 冒烟

[消费代码](../../../tests/Maomi.LLM.Embedding.Packed.Tests/round2/Consumer.cs.in)使用 `ModelLoader`、公开模型适配器和相应会话的 `Run`。Bert、MiniLM 注册 `PackedAdapter`，其余用原适配器。每种模式打开 `AllowFp32Accumulation`。四个 JIT 和指定 `IlcInstructionSet=avx2` 的 AOT 均确认 `UsesFp32Fma=true`。另一份 AOT 未指定 ISA，本次观察为 `false`，因此覆盖自动回退。两份原生程序都检查 `RuntimeFeature.IsDynamicCodeSupported=false`。

每种模式依次处理 [12 份 Safetensors、3 份 MiniLM GGUF、2 份 JevEmbed GGUF](../MODELS.md)。每份输入由重复的 `a` 和空格构成，包含特殊标记后的实际长度分别为 9、16、33，最后一档覆盖两款 JevEmbed 的 32 词元 GQA 分支。每个文件运行后检查受控预留和活动会话归零。六种模式共 306 条向量，详见[逐条记录](../../../tests/Maomi.LLM.Embedding.Packed.Tests/round2/platform.csv)。

| .NET 运行时 | 模式 | 通过数 | 最大分量绝对差 | 最小余弦 | 最大单位范数偏差 |
| --- | --- | ---: | ---: | ---: | ---: |
| 8.0.30 | JIT | 51/51 | 4.45172e-07 | 0.99999999999417 | 7.0471e-08 |
| 9.0.19 | JIT | 51/51 | 4.45172e-07 | 0.99999999999417 | 6.2009e-08 |
| 10.0.11 | JIT | 51/51 | 4.45172e-07 | 0.99999999999417 | 6.2009e-08 |
| 11.0.0 | JIT | 51/51 | 4.45172e-07 | 0.99999999999417 | 6.2009e-08 |
| 11.0.0 | avx2 | 51/51 | 4.45172e-07 | 0.99999999999417 | 6.2009e-08 |
| 11.0.0 | portable | 51/51 | 9.35048e-07 | 0.99999999996345 | 7.0478e-08 |

以第一轮 `b1ff39d` 的 [length 基线摘要及行号](../results/indexes.csv)校验本地 FP32 参考向量。MiniLM 的 GGUF 各对照自己的精度，JevEmbed F32 派生文件对照同源 Safetensors。检查实际词元数、截断标志、维数、分量绝对差 ≤ 1e−4、余弦 ≥ 0.99999 和单位范数偏差 ≤ 1e−4。该小样本只验证跨框架和包路径。长文本、检索集、并发与吞吐使用单独的实验结果。

## 复测

在仓库根目录用 PowerShell 7 运行。`lab` 需保留第一轮的 `models` 目录和 [run.py](../run.py) 生成的 `base-*-length-w4c8-r0.bin` 及同名 CSV。`jev` 下的两个 JevEmbed 模型目录各需 `maomi/jevembed-f32.gguf`。指定一个独立的输出目录和本机可用的逻辑核掩码。每次完整执行会生成新的本地版本号。

```powershell
./tests/Maomi.LLM.Embedding.Packed.Tests/round2/platform.ps1 -r G:/embed-r2/platform -lab G:/embed-lab -jev G:/models/maomi-bench -cache G:/.nuget/packages -mask 0x1400
```

可用 `-stage` 分步执行 `pack`、`build`、`test`、`avx2`、`portable`、`audit`。本次只在所列 Windows x64 平台验过，Native AOT 为 .NET 11。
