# JevEmbed 第三轮投影与门控优化

## 实际建库

四核、4 个工作者、8 个客户端，原始 Safetensors，开启 FP32 快速路径。[统一运行脚本](suite.py) 的 `large` 组逐轮交换运行顺序。每轮重放相同的 32 段文档或 100 条查询，比较三轮总用时中位数。对应数据见[逐轮记录](rounds.csv)与[汇总](summary.csv)，按模型名和 `w4c8` 定位。这里的变化只代表此次同机重放，短查询的差异较小。

| 模型与任务 | 第二轮总秒数 | 第三轮总秒数 | 之前条/秒 | 现在条/秒 | 吞吐变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| KaLM 32 段文档 | 14.334 | 11.535 | 2.232 | 2.774 | +24.27% |
| Qwen3 32 段文档 | 15.789 | 14.068 | 2.027 | 2.275 | +12.23% |
| KaLM 100 条查询 | 3.190 | 3.170 | 31.349 | 31.550 | +0.64% |
| Qwen3 100 条查询 | 3.870 | 3.765 | 25.842 | 26.562 | +2.78% |

跨两种模型的 792 对新旧向量逐条核对了文本键、词元数和截断状态。最大分量绝对误差 3.642e-7，最小余弦 0.999999999995615，最大单位范数偏差 7.122e-8。KaLM、Qwen3 的受控预留高水位分别保持在 2338.97 和 2787.20 MiB。建库期间采样工作集最高值分别从 1544.05 变为 1542.31 MiB、从 1895.27 变为 1900.02 MiB。

## 启用条件

沿用 [第二轮](../round2/jev.md) 的 `CpuKernels.AllowFp32Accumulation = true` 和 AVX2/FMA 要求。默认路径和缺少 FMA 的主机保留原算法。用于打包的临时存储随每次计算结束释放，常量、工作区、原始 Safetensors 和 F32 GGUF 文件均不变。分词、EOS、RoPE、注意力掩码、池化与两次 L2 归一化的约定不变。

* FFN 上投影仍先算出当前一组输出列。门控按 8 路计算 `exp(-abs(x))`，用符号位选择分子，再按原顺序计算 `(x * sigmoid(x)) * up`。复用已有的负指数多项式。256 词元以内每次处理 16 列，更长序列处理 8 列，每工作者的上投影临时区最多 32 KiB。
* 至少 128 词元时，FFN 下投影把 512 个输入通道、16 个输出通道重排到当前工作者的连续存储。KaLM 的输入宽度 4864，最后一块为 256。Qwen3 的输入宽度 3072，恰好为 6 块。对每块的所有词元处理完再读下一块，每次推进 6 行。中间结果写回当前输出切片，下一块从该值续加，分块之间不做水平规约。尾行使用相同的逐输入 FMA 顺序。每工作者只需 32 KiB 加 60 字节对齐空间。
* Qwen3 末层按原规约次序计算下投影。完整观测仍算所有行，普通调用只算用于池化的最后一行。两条路径的结果必须逐位一致。

## 选择分块

[第一轮常驻重排](../encoder-checks/jev-ablation/README.md) 需要额外 1.3–1.7 GiB，未见稳定收益。本轮只在当前输出块内重排输入维切片，评估转置与投影合计成本。使用 1 个逻辑处理器、随机种子 322、.NET 11 Release 和三轮中位数。每组预热 1 次，计时包含分块转置。每个矩阵的权重、输入和门控初值固定。以下是 177 行时的微基准，单位毫秒。上投影含门控，两个宽度均测 512 列。下投影测 128 列。

| 形状 | 第二轮 | 只改门控 | 256×16 | 128×32 | 128×16 | 512×16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 上投影，宽 896 | 2.04 | 1.26 | 1.30 | 1.20 | 1.32 | 1.30 |
| 上投影，宽 1024 | 2.28 | 1.37 | 1.55 | 1.45 | 1.59 | 1.52 |
| 下投影，宽 3072 | 1.29 | — | 1.14 | 1.06 | 1.12 | 1.06 |
| 下投影，宽 4864 | 2.23 | — | 1.75 | 1.62 | 1.80 | 1.68 |

宽 896 的 256×16 与 512×16 两列实际采用 224 与 448 作为输入块长以整除 896。128×32 采用每次 3 行，其余方案每次 6 行。对较短序列转置开销可能抵消收益。例如 74 行、宽 4864 的下投影从 0.94 增至 1.06 毫秒。393 行时该层使用 512×16 由 7.79 降至 3.48 毫秒。这些数字来自共享工作站上的开发探针，存在负载波动。探针源码、逐轮结果在本机 `G:/embed-r3/jevdev/micro.py`、`Program.cs` 和 `v1.csv`。

### 未采用的注意力输出投影重排

最初把宽 2048 的 Qwen3 注意力输出投影也切换为局部重排。该方案在 1024 词元下的最终隐藏态最大绝对误差为 0.00103569031，超过既有 0.001 门槛。恢复该投影的原有计算次序后，最大绝对误差回落到 0.000518798828。保留所有原始门槛。初次失败的原始诊断在 `G:/embed-r3/jevdev/initial.json`，正式结果仅使用收紧后的实现。

## 验证

[投影回归](../../../tests/Maomi.LLM.JevEmbed.Tests/WideProjectionTests.cs) 覆盖 127–133、393 词元，验证 128 词元边界、6 种尾行、跨工作者写入、取消、最终因果层规约次序。分块下投影必须与完整 FP32 重排逐位一致。原有输入宽度为 2048 的输出投影和短序列必须与第二轮实现逐位一致。门控覆盖 1、15、128、256、257、1024 词元及两种模型宽度，逐元素验证负尾、零附近和正尾数值。

实现项目在 .NET 8–11 上均通过 Release 构建，零警告、零错误。JIT 和 NativeAOT 均在 Windows x64、.NET 11.0.0、AVX2/FMA 上运行。分别通过 134 项常规回归、6 项 1024 词元回归和 10 项实际文档回归。两种运行方式报告中的 220 组数值指标逐项相同，原始 Safetensors 的 2 × 4 个实际向量按 FP32 字节计算 SHA-256 也完全相同。JIT 关闭 FMA 后的 25 项冒烟测试通过。GGUF 的每条样例分别对比 PyTorch 与官方 SDPA 两份固定参考，下表取两者最坏值。Safetensors 使用第一轮保留的 PyTorch eager 单条运行结果。

| 参考 | 模型 | 最大向量误差 | 最小余弦 | 最大范数偏差 | 最终隐藏态最大误差 |
| --- | --- | ---: | ---: | ---: | ---: |
| GGUF 常规 | KaLM | 6.557e-7 | 0.999999999985764 | 6.509e-8 | 1.860e-4 |
| GGUF 常规 | Qwen3 | 6.557e-7 | 0.999999999986674 | 5.134e-8 | 4.826e-4 |
| GGUF 1024 | KaLM | 1.453e-7 | 0.999999999999601 | 7.140e-8 | 7.415e-5 |
| GGUF 1024 | Qwen3 | 1.021e-6 | 0.999999999959159 | 3.362e-9 | 5.188e-4 |
| Safetensors 文档 | KaLM | 2.608e-7 | 0.999999999998275 | 5.986e-8 | 未采样 |
| Safetensors 文档 | Qwen3 | 2.534e-7 | 0.999999999996582 | 4.507e-8 | 未采样 |

原始报告位于本机 `G:/embed-r3/jevdev/`，分别为 `jit-{all,long,documents}.json` 和 `native-{all,long,documents}.json`。JIT JevEmbed DLL 的 SHA-256 为 `746192b54272bc0e164a707ab0f36b4c73c96f21dbd487f893505f15e9658979`，NativeAOT 可执行文件为 `5bcf91968df74baa86019cbbb1dfe1b5fbcbb2fceff492d9d3b41a776e08b565`。

### 复跑验证

从仓库根目录执行。输入路径与[第二轮](../round2/jev.md)相同，文档参考字节由 [DocumentTests](../../../tests/Maomi.LLM.JevEmbed.Tests/DocumentTests.cs) 校验。数值测试限定逻辑处理器 10，独立于正式四核矩阵。

```powershell
$lab = 'G:/embed-r3/jevdev/recheck'
$root = 'G:/models/maomi-bench'
$audit = 'F:/workspace/maomi_llm/artifacts/embedding-family-split/jevembed-tokenizer-audit-goldens.json'
$id = 'Maomi.LLM.JevEmbed.Tests'
$env:DOTNET_PROCESSOR_COUNT = '1'
$env:DOTNET_TieredCompilation = '0'
$env:OS = 'Windows_NT'
$env:PROCESSOR_ARCHITECTURE = 'AMD64'
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x400
dotnet build "tests/$id" -m:1 -c Release -p:UseSharedCompilation=false -p:NuGetAudit=false --artifacts-path "$lab/testbuild" -o "$lab/out"
dotnet publish "tests/$id" -m:1 -c Release -r win-x64 -p:PublishAot=true -p:IlcInstructionSet=avx2 -p:UseSharedCompilation=false -p:NuGetAudit=false --artifacts-path "$lab/aotbuild" -o "$lab/aot"
foreach ($suite in @('all','long','documents')) {
    $extra = @()
    if ($suite -eq 'long') { $extra = @('--case','boundary1024') }
    $common = @('--mode','packed','--suite',$suite,'--model-root',$root,'--audit',$audit,'--data','G:/embed-lab')
    dotnet "$lab/out/$id.dll" @common @extra --json "$lab/jit-$suite.json"
    & "$lab/aot/$id.exe" @common @extra --json "$lab/native-$suite.json"
}
dotnet "$lab/out/$id.dll" --mode auto --suite smoke --model-root $root --json "$lab/jit-fmaoff.json"
```

[原始诊断和开发探针](jev-checks.zip)包含失败方案、最终 JIT、NativeAOT 记录、逐轮 v1.csv 和实验程序。复现微基准需把 micro.py 的 src 改为隔离的 R2 源树下 JevEmbed 包目录，按本机设置 dll 和输出目录。在空的实验目录解压后运行，保留首次记录。该探针用于早期选择分块，正式验收使用上面的公开入口及回归项目。
