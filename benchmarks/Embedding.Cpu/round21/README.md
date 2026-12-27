# 第二十一轮向量 CPU 优化

多语 E5 在 6 次配对中都加快了单请求推理。100 个问题的吞吐中位数从 186.00 提高到 250.36 条/s，P95 从 7.56 降到 5.20 ms。同期 ORT 为 213.10 条/s，相对吞吐 1.175 倍。六款模型都还需要进一步验证才能确认稳定达到社区最快参考的 1.2 倍。

## 单请求

在 Windows x64、i5-13600KF 上固定逻辑核 0、2、4、6。基线为 `e95b784`，两版均用 .NET 11 Release，关闭分层编译和 ReadyToRun。Maomi 使用原始 Safetensors，启用 FP32 累加及 AVX2/FMA，BGE、MiniLM L6、英文 E5 和 GTE 使用 PackedAdapter。多语 E5 用现有编码器适配器。社区后端沿用 CommunityCpu 基线中各自吞吐最高的配置，英文 BGE 为 OpenVINO FP32，其他五款为 ORT。速率单位为条/s，时间为毫秒。

| 模型 | 基线 → 新版 | 吞吐变化 | 新版更快 | 同期社区 | 新版 / 同期社区 | 前次社区 |
|---|---:|---:|---:|---:|---:|---:|
| 多语 E5 small | 186.00 → 250.36 | +34.60% | 6/6 | 213.10 | 1.175 | 257.26 |
| 中文 BGE small | 308.85 → 324.36 | +5.02% | 4/6 | 327.42 | 0.991 | 357.46 |
| MiniLM L6 | 527.83 → 565.40 | +7.12% | 5/6 | 361.04 | 1.566 | 585.59 |
| 英文 BGE small | 231.57 → 237.19 | +2.43% | 4/6 | 198.51 | 1.195 | 239.93 |
| E5 small v2 | 264.70 → 253.35 | −4.29% | 4/6 | 254.33 | 0.996 | 276.89 |
| GTE small | 278.39 → 280.94 | +0.92% | 3/6 | 286.69 | 0.980 | 290.43 |

每款每轮独立启动进程，1 个会话按顺序处理 100 个 MLQA 问题，计入分词、前向、池化、归一化和结果构造。预热使用独立文本。第一组三轮用 1226、1227、1228 打乱同一语料，轮换三种引擎的执行顺序。第二组按相同输入顺序复跑，每轮反转引擎先后，模型也逆序。表中分别取六轮吞吐中位数后相除。“新版更快”逐轮比较新版和基线。E5 small v2 有两次较明显回退，逐轮吞吐比的中位数为 1.018，整组六轮吞吐中位数却下降了 4.29%。

工作站共享负载，锁只用于串行化协作进程的正式计时。MiniLM 同期 ORT 单轮为 188.83～574.30 条/s，两组三轮相对吞吐分别约 1.60、1.14。六轮合并后只有它超过 1.2 倍，按前次社区吞吐计算则六款均未达标。详见[逐轮记录](rounds.csv)和[中位数](medians.csv)。

| 模型 | P50 基线 → 新版 | P95 基线 → 新版 | 首次调用基线 → 新版 | 首次调用社区 |
|---|---:|---:|---:|---:|
| 多语 E5 small | 5.08 → 3.90 | 7.56 → 5.20 | 135.90 → 127.58 | 7.78 |
| 中文 BGE small | 3.13 → 2.95 | 4.17 → 4.25 | 104.24 → 93.54 | 4.17 |
| MiniLM L6 | 1.78 → 1.67 | 2.63 → 2.48 | 98.20 → 96.18 | 3.91 |
| 英文 BGE small | 4.14 → 4.05 | 5.56 → 5.40 | 120.62 → 109.78 | 18.52 |
| E5 small v2 | 3.61 → 3.83 | 4.91 → 5.26 | 121.53 → 121.13 | 6.28 |
| GTE small | 3.38 → 3.44 | 4.80 → 4.72 | 114.64 → 120.66 | 4.76 |

首次调用取第一条预热文本，计入按需打包及运行时首次执行，模型加载单独计时。GTE 权重为 F16，仍逐块解码打包，首次耗时增加 6.02 ms。五款 F32 模型首次耗时中位数均下降，和社区后端仍有明显差距。P50 和 P95 分别取每轮从调用到返回的第 50 和第 95 个顺序统计量，再跨轮汇总。

## 四路并发

单进程四个会话共享权重和四个计算名额，每次提交一条，三轮配对。问题每轮 100 条，段落每轮 32 条。

| 模型 | 问题基线 → 新版，条/s | 问题 P95，ms | 段落基线 → 新版，条/s |
|---|---:|---:|---:|
| 多语 E5 small | 387.81 → 387.24 | 13.90 → 14.20 | 37.50 → 40.45 |
| 中文 BGE small | 506.68 → 514.29 | 9.46 → 10.22 | 106.54 → 107.80 |
| MiniLM L6 | 992.21 → 1040.59 | 5.09 → 4.79 | 105.58 → 107.79 |
| 英文 BGE small | 393.16 → 407.30 | 12.71 → 12.02 | 43.59 → 43.96 |
| E5 small v2 | 455.73 → 461.37 | 11.19 → 10.90 | 38.21 → 41.46 |
| GTE small | 479.06 → 501.64 | 10.87 → 10.40 | 36.99 → 40.58 |

多语 E5 问题吞吐下降 0.15%，中文 BGE 的问题 P95 上升约 8%。六款的段落吞吐均有提升。

## 计算路径与验证

- 多语 E5 的 100 个问题覆盖 10～31 个词元。原来不足 32 个查询时注意力逐头串行执行。现在 32 维头、FP32 FMA 且至少 12 个查询时可按头使用空闲名额。偏置改为每次加 8 个分量，1536 维 BERT 前馈层复用按行并行的偏置和 GELU 内核。
- 六行投影用两个输入行基址，保留各分量的 FMA 累加顺序。原先余 4 行和 5 行分别做 3+1、3+2 两轮，现在一次读完对应权重。末尾 7、8 行按 4+3、4+4 算，让更多互相独立的累加链并行执行。
- F32 权重首次访问在原有常量锁中按 16 个输出通道切分转置，只有拿到空闲计算名额的线程才能参与。所有工作线程退出后再发布完整矩阵。取消或失败后可重试。
- [微基准](probe.csv)使用逻辑核 0、2。投影在单线程执行，打包允许两个计算名额。各形状先预热和核对结果，再交错测量 8 组，取组均值的中位数。10、11 行的投影加速 1.26～1.34 倍，16、17 行加速 1.18～1.24 倍。五种打包形状里四种加速，512×512 从 25.13 增至 27.35 微秒。打包测量复用输出数组，排除分配和首次 JIT。
- 正式回归逐项检查输入键、词元数、截断和维度，5,976 个新旧向量逐字节一致，含重复语料。同期社区单请求与 Maomi 的最大分量绝对差为 3.43×10⁻⁷。三套生产程序集在 .NET 8～11 构建通过。Packed.Tests 核对 26,936 个投影位置，并用 5 款 Safetensors 和 MiniLM 的 F32、F16、Q8_0 GGUF 验证取消重试、并发、一致性和批处理。Embedding.Cpu.Tests 内核、JevEmbed 六组内核、Community.Tests 的五款编码器全套检查通过。后者使用 [Encoders 约定的 qualified-final 参考](../encoders.md)，包含 1,335 个分词用例和 145 条质量记录。

## 复现

在仓库根目录执行，Python 环境需要 psutil、NumPy。可先用 `python -B benchmarks/Embedding.Cpu/round21/collect.py` 校验随附的两版向量摘要和中位数。重跑需准备 [Embedding 数据](../README.md)、CommunityCpu 的参考环境，并在 G 盘准备空输出目录。脚本会临时创建独占目录 `formal.lock`。

```powershell
$r = "benchmarks/Embedding.Cpu/round21"
$work = "G:/community-cpu-1227/round21-reproduction"
$baseTree = "$work/old"
$community = "G:/maomi-ocr-main/benchmarks/CommunityCpu"
git worktree add --detach $baseTree e95b784
$env:EMBED_LAB = "G:/embed-lab"
$ref = "F:/workspace/maomi_llm_ocr_cpu/artifacts/ocr-cpu/reference/venv/Scripts/python.exe"
dotnet build "$baseTree/benchmarks/Embedding.Cpu" -c Release -m:2 -p:Candidate=true -o "$work/base"
dotnet build benchmarks/Embedding.Cpu -c Release -m:2 -p:Candidate=true -o "$work/new"
$common = @("--base", "$work/base", "--new", "$work/new", "--lock", "$work/../formal.lock", "--community", $community, "--reference-python", $ref)
python -B "$r/measure.py" @common --output "$work/formal"
python -B "$r/measure.py" @common --output "$work/replay" --reverse --workloads query1 --indices 5 4 2 1 0 3
python -B "$r/collect.py" --source $work --output "$work/report"
```

微基准将基线源码置于独立命名空间，只在临时输出目录写入副本。下列命令适用于 Windows PowerShell 7。

```powershell
$src = git show e95b784:src/Maomi.LLM.Runtime.Embedding.Shared/PackedProjection.cs
$src.Replace("namespace Maomi.LLM.Runtime.Models.Embedding", "namespace Previous") | Set-Content "$work/previous.cs"
dotnet build "$r/probe" -c Release -m:2 -p:Previous="$work/previous.cs"
$proc = Get-Process -Id $PID
$mask = $proc.ProcessorAffinity
try {
    $proc.ProcessorAffinity = 0x5
    dotnet "$r/probe/bin/Release/net11.0/probe.dll" > "$work/probe.csv"
} finally {
    $proc.ProcessorAffinity = $mask
}
```
