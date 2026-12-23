# YOLOv8n FP32 默认 Native AOT · 2026-12-23

在 Windows x64 的 i5-13600KF 上，默认 .NET 11 Native AOT 构建报告 SSE2 可用，AVX2 和 FMA 不可用。第一轮构建为每个输入执行通用 ONNX 图，P50 为 8,153.82 ms。第二轮复用 YOLOv8n 专用计划，P50 为 86.69 ms，两个中位数之比为 94.06。该比值只适用于这里的默认 AOT 内核对照。相同 CPU 上的 v3 AOT 为 29.86 ms。实际服务、解码和视频吞吐见上层基准。

## 执行路径

默认的 `YoloRuntime.Load` 和 `LoadShared` 允许 FP32 累加。加载时先核对导出图、属性、连接、形状和常量，继续允许 63 对学习参数变化。自动指令集和自动 FMA 策略下，有 SSE2 的进程能复用 74 步计划。关闭 FP32 累加、显式标量、显式禁用 FMA、缺少 SSE2 或遇到其他导出图时使用通用图。显式要求 AVX2 或 FMA 的配置沿用 Runtime 的加载检查。显式 AVX2 将卷积限制在 AVX2，即使机器支持 AVX-512。

SSE2 每次计算六个像素的八个输出通道，两次完成一个 16 通道权重块。直接卷积与 Winograd 共享同一个乘加循环。JIT 禁用 AVX 后，`Tile128` 归约部分使用 XMM0–11 累加、XMM12–13 装入权重、XMM14 广播输入、XMM15 保存中间乘积。内层的 12 次乘法和 12 次加法均在寄存器完成。反汇编来自 JIT，Native AOT 用运行时特性、预算与输出哈希交叉检查。

SSE2 路径中，连续输入的深层 1×1 点积最多累加 128 项，3×3 每个核行按最多 64 项归约。Winograd 按 32 个输入通道分段。最后不足一段的部分只读取有效通道。SiLU 和检测头沿用同一范围归约和七次多项式，极端指数回到 `MathF.Exp`。DFL 在无 AVX 时用 SSE 比较和重排得到每组 16 个值的最大值。

| 构建和计划 | 模型 B | 单会话 B | 合计 B |
|---|---:|---:|---:|
| 第一轮默认 AOT 通用图 | 21,225,059 | 32,313,856 | 53,538,915 |
| 第二轮默认 AOT、v3 AOT 和 JIT，Winograd | 26,837,603 | 19,323,456 | 46,161,059 |
| 第二轮 40 MiB 预算，直接卷积 | 21,225,059 | 19,323,456 | 40,548,515 |

模型加首会话的受控内存下降 7,377,856 B。默认 AOT 预热后各轮迭代边界采到的最大工作集从 117,477,376 B 变为 122,675,200 B。两类数字分别描述预算计费和操作系统驻留内存。展开权重与否仍由共享剩余额度和首会话空间决定。

## Windows 内核消融

Windows 10.0.26300，.NET SDK 11.0.100、运行时 11.0.0，Release、JIT 关闭分层编译。进程亲和性为逻辑 CPU 8、10，两个计算许可，`DOTNET_PROCESSOR_COUNT=2`。系统其他逻辑核有并行任务。使用与[首轮报告](README.md)相同的十张调优输入、模型和 ORT CPU 1.20.1。每进程预热三次，再轮询十张。计时仅包围 `Run`，输入复制、SHA-256、存盘、ORT 对照和单独的三轮分层跟踪在计时外。通用图跳过分层跟踪。

| 模式 | 各轮 P50，ms | 合并 P50，ms | 平均 CPU，ms | 最大单次托管分配，B |
|---|---|---:|---:|---:|
| 第一轮默认 AOT，通用图 | 8,153.82 | 8,153.82 | 8,053.13 | 0 |
| 第二轮默认 AOT，SSE2 | 87.32 / 86.30 / 86.77 | 86.69 | 169.79 | 0 |
| 第二轮默认 AOT，SSE2，40 MiB | 120.77 | 120.77 | 228.13 | 0 |
| 第二轮 v3 AOT，AVX2/FMA | 29.55 / 29.43 / 30.25 | 29.86 | 56.77 | 0 |
| 第一轮 JIT，AVX2/FMA | 32.57 / 29.58 / 29.44 | 29.67 | 59.38 | 1,120 |
| 第二轮 JIT，AVX2/FMA | 30.08 / 29.86 / 30.61 | 30.25 | 59.90 | 1,120 |

通用图和 40 MiB 各 10 个计时样本，其他各 30 个。JIT 新版 P50 增加约 2.0%，三轮中一轮更快、两轮更慢。旧版最大单次 72.58 ms，新版为 34.78 ms。这里的消融版本早于后续 AVX-512 直卷与 Windows 可选调度调整，保留了隔离前后的源码副本。最终冻结版的工程验收另见下文。

## 数值验证

下表比较 10 个不同输入各一次的原始输出。每张图 33,600 个坐标、672,000 个分类分数。

| 路径 | bus 最大坐标差 | zidane 最大坐标差 | 十张最大坐标差 | 坐标差 > 0.001 个数 | 最大分类差 | 跨 0.25 |
|---|---:|---:|---:|---:|---:|---:|
| 第一轮通用图 | 0.000580 | 0.000854 | 0.001221 | 2 | 0.00000405 | 0 |
| SSE2 Winograd | 0.000977 | 0.000977 | 0.002502 | 19 | 0.00000650 | 0 |
| SSE2 直接卷积 | 0.001587 | 0.001648 | 0.003174 | 74 | 0.00001773 | 0 |
| AVX2/FMA Winograd | 0.000885 | 0.000801 | 0.002686 | 12 | 0.00000739 | 0 |

初版 SSE2 直接沿用 FMA 的分段，十张里有 29 个坐标差超过 0.001，其中 5 个来自两张固定图。分别考察点卷积、3×3、Winograd 分段和 SiLU 计算顺序后，选用上文的 128 / 64 / 32 配置。固定两张图在 SSE2 Winograd 下的原始坐标差均为 0.0009765625。40 MiB 直接卷积在两张图上分别有 10 个原始坐标超出 0.001。按冻结清单校验最终框，默认 AOT 和 40 MiB AOT 都得到 5 和 3 个框，类别与顺序一致，最大最终坐标差分别约 0.0000610 和 0.0001221 像素，最大置信度差分别约 3.58×10⁻⁷ 和 5.96×10⁻⁷。

第一轮 JIT、第二轮 JIT 和 v3 AOT 的十张原始输出逐字节相同。分别禁用 AVX 和 AVX2 的 JIT 与默认 AOT 的十张输出逐字节相同。样本用于选择分段和定位误差，正式 COCO 指标需按对应指令路径独立验证。

## 复现

在仓库根目录运行。`$accept` 为已有真实模型验收目录。将本轮 `benchmarks/Maomi.LLM.Yolo.KernelBenchmarks` 复制到第一轮源码副本中的对应目录后，使用 `-Runtime NativeAot -AllowGeneric` 复现通用图。`-AllowGeneric` 允许记录回退结果，实际选择见 `run.log` 的 `specialized` 字段。每次使用新的输出目录。

```powershell
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 1280
$env:DOTNET_PROCESSOR_COUNT = '2'
$kernel = 'benchmarks/Maomi.LLM.Yolo.KernelBenchmarks'
$accept = 'F:/workspace/maomi_llm/artifacts/yolo-acceptance'
$cases = @("$accept/tensors-csharp-bus-a8f4/input.f32le.bin", "$accept/tensors-csharp-zidane-a8f4/input.f32le.bin")
$cases += Get-Content artifacts/coco/warm0.txt | ForEach-Object { "artifacts/tensors/$_.input" }
dotnet restore $kernel
foreach ($round in 1,2,3) {
    foreach ($mode in 'Jit','NativeAot','NativeAotV3') {
        $out = "artifacts/round2/replay/$mode-$round"
        & "$kernel/run.ps1" -Model artifacts/yolov8n -Inputs $cases -Output $out -Threads 2 -Repetitions 10 -Runtime $mode
    }
}
& "$kernel/run.ps1" -Model artifacts/yolov8n -Inputs $cases -Output artifacts/round2/replay/direct -Threads 2 -Repetitions 10 -Runtime NativeAot -BudgetMiB 40
```

`NativeAotV3` 需要 x86-64-v3 主机。原始数据在 `artifacts/round2/aot`。`summary.py` 检查各轮输出哈希并生成 `summary.csv`。`previous-run` 和 `sse2-direct` 分别保存两组单轮结果，`native-1` 至 `native-3`、`native-v3-1` 至 `native-v3-3`、`jit-before-*` 和 `jit-source-*` 保存三轮结果。`repro-default` 和 `repro-v3` 保存专用构建的环境、输入哈希、逐层计数和 ORT 对照。`sweep.csv`、`sweep2.csv` 为分段和 SiLU 探索记录。`kernels-jit.asm` 与 `kernels-sse.asm` 为两种 JIT 反汇编。

## 最终源码工程验收

两端使用同一份 449 文件归档，包含 AVX-512 直卷、显式 AVX2 指令上限、SSE2 路径及 CLI 所需的模型项目。归档 `linux/final.tar.gz` 的 SHA-256 为 `4798e39698308af7931946b886817f1f8883fb36d52970ffc75804bc4be3de75`。在 Windows 固定逻辑 CPU 8、10，在 Ubuntu 26.04 的 Ryzen 7 8745H 上用 `taskset -c 6,7`。两端先核验每个源码文件，再分别本地打包 Runtime、Runtime.Onnx 和 Runtime.Vision.Yolo 0.1.5，独立消费者仅引用 YOLO 包，通过传递依赖恢复另外两个包。

| 平台 | SDK | JIT 独立消费 | .NET 11 默认 AOT | .NET 11 v3 AOT |
|---|---|---|---|---|
| Windows x64 | 11.0.100 | 8.0.30、9.0.19、10.0.11、11.0.0 | 512 和 40 MiB 通过 | 512 和 40 MiB 通过 |
| Linux x64 | 11.0.101 | 8.0.34、9.0.23、10.0.16、11.0.1 | 512 和 40 MiB 通过 | 512 和 40 MiB 通过 |

独立消费者使用首轮的 `PackageProbe.cs.in` 和 `PackageProbe.csproj.in` 复现步骤，低预算复测在命令末尾加 `--direct`。两端合计 16 组均检查模型加载、两个独立会话、两张图的类别、顺序、坐标、置信度、重复结果和预算释放。默认 AOT 两端均显示 SSE2=true、AVX2=false、FMA=false，v3 两端均显示 AVX2=true、FMA=true。

Windows 首次还原时额外来源含同版本旧 Maomi 包，探针因缺少 `DetectNchw` 编译失败。改用只含平台包的额外源和独立缓存后，三个还原包与本地构建的 SHA-256 均相同。失败日志保留在 `windows/logs/first-restore-collision.log`。

两端都执行了默认测试、`--kernel-tests`、`DOTNET_EnableAVX=0` 和 `DOTNET_EnableHWIntrinsic=0` 对应回归。验证覆盖指数函数 18 万点、显式 AVX2 限制、严格累加、非有限输入、同构微调、未知图、损坏模型、并发、取消与预算边界。正常 JIT 和禁用 AVX 的 JIT 还通过实际 PNG 调用 `Detect`，每张重复三次。按相同指令路径比较，两端导出的输入和原始输出逐字节一致。

CLI 在 Windows 上 JIT、默认 AOT 各通过 57/57，Linux 各通过 55/55。Windows 多两项 NUL 设备测试。最终独立消费和 CLI 记录位于 `windows/logs` 与 `linux/final/logs`。运行 `python verify-results.py linux/final windows` 可复核源码清单、两张 PNG 的输入输出、消费端预算和最终框数量。`evidence.zip` 保存每种路径一份原始张量，同内容的重复轮次只保存逐次计时与输出哈希。
