# JevEmbed 第二轮长文本优化

## 分组查询注意力

KaLM mini 有 14 个查询头，每 7 个共享一组 K/V，头宽 64。Qwen3 0.6B 有 16 个查询头，每 2 个共享一组 K/V，头宽 128。原先的 AVX2 路径按查询行处理，将 K 和 V 读入寄存器后转成双精度计算点积与加权和。393 词元的单核探针中，两种模型的注意力都占约三分之一的总耗时。

新路径仅在显式启用 `CpuKernels.AllowFp32Accumulation`、CPU 支持 AVX2 和 FMA 且总词元数至少为 32 时使用。原有 Safetensors 和 F32 GGUF 两种来源都走同一内核。其它输入继续使用原累加路径。没有更改模型文件、分词、位置、归一化或池化约定。

1. 每个 KV 头只重排一次完整的 16 键分块。旋转后的 K 写入已空闲的另一块 K 缓冲。V 从原投影直接重排成按 16 个输出维度连续存储的面板，跳过单独的头转置。
2. 同组查询头共用同一份面板。每次至多六个查询，复用 `PackedProjection` 计算 QK 和概率加权的 V。每个工作者最多临时使用 24 KiB 分数数组和 8 KiB 尾块。常量和会话工作区的预留不变。
3. KaLM 使用全部位置。Qwen3 在每块内按最后一个查询位置截断 K/V 的读取范围，K 向上对齐到 16。各行分别在 softmax 前将不可见位置填为负无穷。单行末查询的绝对位置为 N−1，仍能访问全部键。完整隐藏态观测按原规则保留所有位置。

## 单核开发消融

同一台 Windows x64 工作站，i5-13600KF，.NET 11 Release，固定逻辑 CPU 10，关闭分层编译。每种配置一个进程、一会话，设置 6 GiB 受控上限，原始 Safetensors 权重。以一条短文本预热，再顺序运行第一轮 `doc-w4c8-r0` 对应的前四条真实文档，长度依次为 74、393、177 和 100。每个版本只测一轮，工作站同时有其它任务。表中为同步调用的毫秒数，不含加载和预热。内部计时使用生成副本中的时间戳，涵盖检查、打包和注意力计算。旧版的 V 转置计在注意力之前，新版直接打包 V 计在注意力内。

| 模型与路径 | 74 | 393 | 177 | 100 | 合计 | 其中注意力合计 | 峰值工作集 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KaLM 原路径 | 518.75 | 3886.98 | 1403.76 | 727.92 | 6537.41 | 1816.00 | 1470.39 |
| KaLM FP32 GQA | 503.22 | 2858.11 | 1251.25 | 643.22 | 5255.80 | 176.62 | 1470.47 |
| Qwen3 原路径 | 614.65 | 4672.16 | 1590.23 | 835.79 | 7712.83 | 2062.26 | 1793.59 |
| Qwen3 FP32 GQA | 559.93 | 3292.13 | 1308.44 | 734.63 | 5895.13 | 226.98 | 1793.54 |

四条文本合计，KaLM 吞吐从 0.612 升至 0.761 条/秒，Qwen3 从 0.519 升至 0.679 条/秒。这组数字只衡量开发样本。完整 32 段建库应查看本轮统一四核矩阵。开发原始记录保留在本机 `G:/embed-r2/jevdev/jevembed-*-base.jsonl` 和 `*-gqa.jsonl`，每行包含文本键、耗时、分段时间、完整向量和工作集。对照第一轮 [KaLM](../results/torch-jevembed-kalm-mini-doc-t4b1-r0.csv) 与 [Qwen3](../results/torch-jevembed-qwen3-0.6b-doc-t4b1-r0.csv) 的同键 PyTorch 输出，数值如下。

| 模型 | 新旧最大绝对误差 | 相对 PyTorch 最大绝对误差 | 平均绝对误差 | 最小余弦 |
| --- | ---: | ---: | ---: | ---: |
| KaLM | 1.602e-7 | 1.9372e-7 | 3.109e-8 | 0.9999999999989522 |
| Qwen3 | 2.143e-7 | 2.3842e-7 | 4.566e-8 | 0.9999999999979832 |

## 回归

实现项目在 .NET 8、9、10、11 上的 Release 构建均无警告和错误。实际运行回归的环境为 .NET 11 JIT 和 win-x64 NativeAOT AVX2。两个运行方式各自通过 GGUF 冻结模型的 `--mode packed --suite all` 133 项和 `boundary1024` 5 项，报告中的全部数值指标相同。JIT 关闭 FMA 后的另一次冒烟测试通过 25 项。1024 词元下，对独立 PyTorch 与官方 SDPA 两个参考取最大值，KaLM 最终隐藏态偏差 3.195e-5，向量偏差 1.155e-7。Qwen3 分别为 4.521e-4 和 1.133e-6，末行优化与完整观测向量逐位相同。合成测试覆盖长度 31、32、33、35、36、37、47、48、49、79、129，直接对比原双精度路径，还验证取消、调度名额回收、修改最后一行 V 不影响前面查询。两个配置的全套短样本与 1024 词元测试共同覆盖了分词、截断、隐藏态、向量、取消和生命周期，不能据此推断其它架构的精度。

| 输入与参考 | 模型 | 最大向量绝对误差 | 最小余弦 | 最大范数偏差 |
| --- | --- | ---: | ---: | ---: |
| GGUF 12 条常规样本，双参考 | KaLM | 6.594e-7 | 0.999999999984048 | 6.711e-8 |
| GGUF 12 条常规样本，双参考 | Qwen3 | 5.514e-7 | 0.999999999990540 | 6.963e-8 |
| GGUF 1024 词元，双参考 | KaLM | 1.155e-7 | 0.999999999999695 | 3.587e-8 |
| GGUF 1024 词元，双参考 | Qwen3 | 1.133e-6 | 0.999999999945125 | 3.732e-8 |
| Safetensors 4 条文档，PyTorch | KaLM | 1.938e-7 | 0.999999999998953 | 2.641e-8 |
| Safetensors 4 条文档，PyTorch | Qwen3 | 2.385e-7 | 0.999999999997985 | 4.032e-8 |

新增 [DocumentTests](../../../tests/Maomi.LLM.JevEmbed.Tests/DocumentTests.cs) 对同一批 4 条文档执行 2 个模型，另含 1 个分组注意力合成测试。JIT 和 NativeAOT 均通过 9 项，8 组实际输出向量各自的 FP32 字节摘要逐项相同。加载器验证原始模型文件。测试同时固定输入顺序、词元数、截断标志与 PyTorch 向量文件摘要。文档对照使用第一轮 [FP32 eager 单条推理](../reference.py) 生成的结果，未重新测量 PyTorch 耗时。KaLM 明确传入非因果掩码并按有效词元取均值，Qwen3 使用因果注意力和最后位置。两种模型均追加 EOS 并进行两次 L2 归一化。开发表使用 Python 对向量计算误差，回归表使用 C# 逐分量累加，余弦末位可能有舍入差异。

本机原始测试报告放在 `G:/embed-r2/jevdev/`。GGUF 的首轮 JIT DLL 和 NativeAOT 可执行文件摘要分别为 `7e208587516daf192a5c144ee9754fe1461ed656d63b7fe52d3a3e89ea8120eb` 和 `07e9c9a5f6d8cd576820de9f387aa456697cd5bac38b1f269592c32de282831c`。共享投影尾块更新、增加文档入口后，重新构建并复跑了 JIT 全套与长文本，指标仍与 AOT 相同。文档测试使用的 JevEmbed DLL 和 AOT 程序摘要分别为 `f50a47c7e6e55e6866bc2212d5a1495207636f5e47e6fc0a1cb702b816f69fcc` 和 `11fd7d31906da2cb5134429eaa14493a1fe5a0712f9c2a0e4db7206923729e91`。

从仓库根目录复跑验证，以下路径对应测试主机。`--data` 读取第一轮保留的 `base-jevembed-*-doc-w4c8-r0.tsv` 和 `torch-jevembed-*-doc-t4b1-r0.bin`，完整 SHA-256 在测试代码中。

```powershell
$lab = 'G:/embed-r2/jevdev/recheck'
$root = 'G:/models/maomi-bench'
$audit = 'F:/workspace/maomi_llm/artifacts/embedding-family-split/jevembed-tokenizer-audit-goldens.json'
$id = 'Maomi.LLM.JevEmbed.Tests'
$env:DOTNET_PROCESSOR_COUNT = '1'
$env:DOTNET_TieredCompilation = '0'
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0x400
dotnet build "tests/$id" -m:1 -c Release -p:UseSharedCompilation=false -p:NuGetAudit=false --artifacts-path "$lab/tests" -o "$lab/out"
dotnet "$lab/out/$id.dll" --mode packed --model-root $root --audit $audit --suite all --json "$lab/all.json"
dotnet "$lab/out/$id.dll" --mode packed --model-root $root --suite long --case boundary1024 --json "$lab/long.json"
dotnet "$lab/out/$id.dll" --mode packed --model-root $root --suite documents --data G:/embed-lab --json "$lab/docs.json"
dotnet "$lab/out/$id.dll" --mode auto --model-root $root --suite smoke --json "$lab/fmaoff.json"
# 在 Windows x64 进程内恢复隔离 shell 缺少的主机环境字段
$env:OS = 'Windows_NT'
$env:PROCESSOR_ARCHITECTURE = 'AMD64'
dotnet publish "tests/$id" -m:1 -c Release -r win-x64 -p:PublishAot=true -p:IlcInstructionSet=avx2 -p:UseSharedCompilation=false -p:NuGetAudit=false --artifacts-path "$lab/aotbuild" -o "$lab/aot"
& "$lab/aot/$id.exe" --mode packed --model-root $root --audit $audit --suite all --json "$lab/native-all.json"
& "$lab/aot/$id.exe" --mode packed --model-root $root --suite long --case boundary1024 --json "$lab/native-long.json"
& "$lab/aot/$id.exe" --mode packed --model-root $root --suite documents --data G:/embed-lab --json "$lab/native-docs.json"
```
