# YOLOv8n FP32 专用执行器诊断 · 2026-12-23

第二轮已增加 SSE2 专用路径。默认 Native AOT 的计时、精度、复现和工程验收见[第二轮报告](AOT-ROUND2.md)。下文保留第一轮的 AVX2/FMA 基准和兼容性记录。

在 Intel Core i5-13600KF 上，同一份模型使用 512 MiB 共享预算时，单线程从输入张量到原始输出的中位数为 55.58 ms，双线程为 29.27 ms。将预算压至 40 MiB，运行时选择直接卷积，分别为 75.31 和 40.14 ms。两组均复用同一布局、SiLU、检测头和调度器。这里测量的是 Winograd 权重展开的增量收益。完整 COCO、服务和视频对照见上层视觉基准。

## 复现

Windows 10.0.26300、i5-13600KF（6P + 8E、20 逻辑处理器，63.8 GiB 可见内存）、.NET SDK 11.0.100、运行时 11.0.0、Release JIT、关闭分层编译。进程可使用逻辑 CPU 8 和 10，单线程允许在两者间迁移。其他逻辑核还有并行工作负载。Python 使用 numpy 1.26.4、onnx 1.17.0 和 onnxruntime 1.20.1 CPU。模型 SHA-256 为 `a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d`。三轮消融的 net11.0 YOLO DLL SHA-256 为 `dcbf5ce3b69bc78970798141d55ecf97263d6a15382d8b8955e7fe56423635fd`。

从仓库根目录运行。`$accept` 指向验收模型和两张已有输入张量所在目录，`warm0.txt` 来自 VisionCpu 的调优集。每个输入均为 1×3×640×640 个小端 FP32。每轮用独立输出目录，保留完整输入和代码哈希。

```powershell
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 1280
$kernel = 'benchmarks/Maomi.LLM.Yolo.KernelBenchmarks'
$accept = 'F:/workspace/maomi_llm/artifacts/yolo-acceptance'
$cases = @("$accept/tensors-csharp-bus-a8f4/input.f32le.bin", "$accept/tensors-csharp-zidane-a8f4/input.f32le.bin")
$cases += Get-Content artifacts/coco/warm0.txt | ForEach-Object { "artifacts/tensors/$_.input" }
dotnet restore $kernel
foreach ($round in 1,2,3) {
    $modes = if ($round -eq 2) { 40,512 } else { 512,40 }
    foreach ($threads in 1,2) {
        foreach ($mib in $modes) {
            $out = "artifacts/kernel/ablation-t$threads-m$mib-r$round"
            & "$kernel/run.ps1" -Model "$accept/yolov8n" -Inputs $cases -Output $out -Threads $threads -Repetitions 10 -BudgetMiB $mib -Disassemble:($round -eq 1)
        }
    }
}
python "$kernel/aggregate.py" artifacts/kernel
```

计时前复制输入至会话，计时区段覆盖 `Run` 的调度、布局转换、卷积、DFL、分类 sigmoid 与原始输出写入。每进程先跑三次，再轮询十个输入，最后单独剖析三次。哈希、落盘、ORT 比较和逐层计数均在主计时外。前两张是 bus、zidane，另八张来自 COCO 调优集。`aggregate.py` 检查各线程数和轮次同预算、同模型、同输入的输出哈希一致。分层测量按每层九次取中位数，时间包含该层的工作分派和汇合。

## 直接卷积与 Winograd

|线程|路径|三轮 P50，ms|合并 30 次 P50，ms|平均进程 CPU，ms|最大单次托管分配，B|
|---:|---|---|---:|---:|---:|
|1|直接卷积|74.80 / 77.40 / 74.62|75.31|73.96|0|
|1|30 层 Winograd|56.41 / 55.27 / 54.84|55.58|59.38|0|
|2|直接卷积|39.40 / 45.83 / 38.66|40.14|76.56|0|
|2|30 层 Winograd|29.00 / 29.83 / 28.81|29.27|59.90|1,120|

Windows 进程 CPU 读数以 15.625 ms 为常见步长。双线程 Winograd 有一次进程分配 1,120 B，另 29 次为零。双线程第三轮有一次 54.43 ms。保留所有样本，工作集只在迭代边界采样。

|单线程阶段|直接卷积 ms|Winograd 方案 ms|
|---|---:|---:|
|3×3，步幅 1|44.724|26.122|
|3×3，步幅 2|11.467|10.856|
|1×1|16.105|15.358|
|布局和拼接|1.024|0.859|
|三次 SPPF 池化|0.194|0.188|
|三路 DFL 和分类输出|1.350|1.296|

Winograd 方案中 30 个变换卷积合计 24.056 ms，另两个 16 通道卷积保留直接计算，共 2.065 ms。各层中位数之和为 54.678 ms，卷积占约 95.7%。检测头全部卷积和解码占 16.773 ms，其中 80×80 分类支路 `22.cv3.0.1`、`22.cv3.0.0` 最高，分别耗时 2.821 和 2.271 ms。双线程下分别为 1.471 和 1.199 ms。对应工作线程累计墙钟与层墙钟之比约 1.90。Windows 每个工作线程进入和退出计算段时读取 QueryThreadCycleTime，Linux 探针使用线程 CPU 纳秒，原始列标明单位。线程累计墙钟包括被抢占时间。

### 图与内存

opset 17 的真实图有 233 个节点，64 Conv（含 DFL）、58 Sigmoid、58 Mul、19 Concat、9 Split、8 Add、5 Reshape、3 MaxPool、2 Resize、2 Slice、2 Sub，另有各 1 个 Transpose、Softmax、Div。原图卷积 4,371,993,600 MAC，按每次乘加两次浮点运算计 8,743,987,200 FLOPs，卷积参数 3,151,904 个。按原图每个输入和输出张量的完整尺寸分别累加，逻辑读 340,247,972 B、写 249,488,000 B。这些数字用于比较图结构，硬件缓存命中和实际 DRAM 流量未测量。

图指纹包含节点、形状、连接、属性、DFL 投影、网格和步长。仅 63 组已学习卷积权重和偏置的数据内容可变，数据位置与长度也参与校验。模板匹配后仍执行通用编译器的图校验。其他导出、严格累加或缺少 AVX2/FMA 的场景沿用通用图。专用计划把 233 个节点组合成 74 个步骤，C2f 在同一 NHWC 存储上切分和汇合，SPPF 做横纵最大池化，三路检测头直接写入 84×8400 输出。直接卷积一次计算 6 个像素 × 16 个通道。Winograd F(2×2,3×3) 同时处理六个输入块。反汇编的 Tile 和 Multiply 归约循环使用 12 个 YMM 累加器、2 个权重寄存器、6 次广播和 12 次向量 FMA，内层没有向量栈溢出读写。

|内存项目|直接卷积 B|Winograd 方案 B|
|---|---:|---:|
|实际打包参数|12,607,552|18,220,096|
|模型预算|21,225,059|26,837,603|
|单会话预算|19,323,456|19,323,456|
|模型加首个会话|40,548,515|46,161,059|
|加载累计托管分配，六轮范围|27,047,344–27,047,568|32,676,896–32,685,792|
|加载时间，六轮范围 ms|123.94–131.92|134.12–149.31|

初始 ONNX 图沿用文件长度加 8 MiB 的驻留预算。打包时 16 MiB 解析额度容纳 12,607,552 B 基础权重，另行申请 5,612,544 B 展开量。决策时将解析额度和一个会话之间的差额短暂计入共享预算。合计剩余量恰好 46,161,059 B 可用 Winograd，少一字节时选择直卷。模型释放时归还展开额度，其他模型和在用会话的占用均参与决策。预算用于受控内存，加载累计分配来自 GC.GetTotalAllocatedBytes，两项均有别于进程 RSS。会话内工作区为 11,581,760 B，包含首层同时存活的两个带边框张量及后续复用的 Winograd 临时区。共享预算可被后续请求使用，创建会话时仍需实际申请额度。

### 误差和实验取舍

真实 PNG 通过 `Detect` 生成的输入和原始输出分别与两张历史输入和本次内核输出逐字节一致。对相同张量用 ORT CPU 1.20.1 计算逐元素差。

|路径|bus 原始坐标最大差|zidane 原始坐标最大差|十张坐标最大差|十张坐标差 > 0.001 数量|十张分类最大差|跨 0.25 个数|
|---|---:|---:|---:|---:|---:|---:|
|Winograd|0.00088501|0.00080109|0.00268555|12 / 336,000|0.000007391|0|
|直接卷积|0.00152588|0.00091553|0.00341797|31 / 336,000|0.000006437|0|

Winograd 两张固定图符合 0.001 原始输出容差，40 MiB 直卷在 bus 的 8 个原始坐标超出该值。两种路径的最终框均符合冻结验收清单，bus 5 框，zidane 3 框，顺序和标签一致，最大坐标偏差 0.0001221 像素，最大置信度偏差 4.48×10⁻⁷。这里的十张样本只供诊断，mAP 以单独隔离的正式验证集为准。

早期相同两张输入的单线程候选记录在 `artifacts/kernel/development.csv`。每个候选 6–12 个预热后样本，开发期间的 CPU 负载和亲和性有变化。

|候选|P50 ms|实验结果|
|---|---:|---|
|direct-v1|317.39|向量 Exp 反汇编显示双精度转换和函数调用|
|direct-v2|74.62|范围归约加七次多项式，极值回到 MathF.Exp，18 万点回归容差 2 ULP|
|direct-v3|71.55|偏置在点积之后加入|
|winograd-v4|54.05|仅对步幅 1、输入通道至少 32 的 3×3 卷积启用|
|winograd-v5|56.44|扩至 16 通道后减速且两张误差均增大，撤回|
|stable-v6|56.23|按符号分解 sigmoid 的误差偏大，保留可分离 SPPF|
|fast-v7|71.34|单次范围 53.56–76.16 ms，波动较大|
|partial-v8 至 v12|52.50–60.21|比较不同分段，均有至少一张固定图原始坐标最大差超过 0.001|
|partial-v13|54.49|大通道连续 1×1 按 32 个通道分段，3×3 按核行分段，两张均通过|

### 工程验收

`tests/Maomi.LLM.Yolo.Tests` 默认检查以及 `--kernel-tests <模型目录>` 覆盖同模板微调、未知图回退、严格模式、非有限输入、取消重入、并发输出、模型延迟卸载、预算字节边界和双模型共用预算。分别设置 `DOTNET_EnableAVX2=0` 和 `DOTNET_EnableHWIntrinsic=0` 的测试也通过。

消融后修复了损坏模型的加载异常。匹配阶段遇到非法字段时，由通用 ONNX 编译器按原顺序校验。回归样本在每次改动后重新计算包内 SHA-256。非法 UTF-8 初始化器名称、长度超过 Int32.MaxValue 的字段均返回 `InvalidDataException`。同时包含 IR 11 和非法 UTF-8 时先返回 `NotSupportedException`。三个样本的异常类型和消息均与禁用 FP32 累加的通用路径一致，加载失败后共享预算归零。单独修改 DFL 投影或节点名称会切到通用图，修改分类偏置仍命中专用图并改变预期分类输出。

修复后重新构建的 net11.0 YOLO DLL 在本地包、内核基准、真实模型测试和独立消费项目中 SHA-256 均为 `625f6f67ccfc87e46a4b4e625e7fb6c99eee2c49a8db1c6036f2065c29f8c8b3`。512 MiB 单线程与 40 MiB 双线程各复测十张，每个原始输出张量均与相应消融首轮逐字节一致。两张 PNG 的输入和输出也逐字节匹配。复测与 AOT 构建并行进行，其耗时单独保存。

独立项目模板为 `PackageProbe.csproj.in` 和 `PackageProbe.cs.in`。复制到空目录并改名为 `Probe.csproj`、`Program.cs`，将本地构建的 0.1.5 版 Runtime、Runtime.Onnx、Runtime.Vision.Yolo 三个包放入 `feed`。环境变量 `FrameworkPackages` 指向仅包含 SDK 引用包、运行时包、ILLink 和 ILCompiler 的本地源。同版本 Maomi 包只能来自本次构建的 `feed`。完整全局缓存可能包含另一个 0.1.5 构建，复测时核对还原包与 `feed` 的 SHA-256。测试只调用公开 API，核对两个入口、重复结果、冻结检测框、预算与释放状态。把仓库的 `tests/Maomi.LLM.Yolo.Tests/fixtures/yolo-real-model-acceptance.json` 复制到独立目录并命名为 `acceptance.json`。从该目录运行以下命令。

```powershell
$accept = 'F:/workspace/maomi_llm/artifacts/yolo-acceptance'
$fixture = @("$accept/yolov8n", "acceptance.json", "$accept/tensors-csharp-bus-a8f4/input.f32le.bin", "$accept/tensors-csharp-zidane-a8f4/input.f32le.bin")
$cache = if ($env:NUGET_PACKAGES) { $env:NUGET_PACKAGES } else { "$env:USERPROFILE/.nuget/packages" }
$env:FrameworkPackages = (New-Item -ItemType Directory -Path 'platform-feed').FullName
foreach ($family in 'microsoft.netcore.app.*','microsoft.aspnetcore.app.*','microsoft.windowsdesktop.app.*','microsoft.dotnet.ilcompiler','runtime.win-x64.microsoft.dotnet.ilcompiler','microsoft.net.illink.tasks') {
    Get-ChildItem "$cache/$family/*/*.nupkg" | Copy-Item -Destination $env:FrameworkPackages
}
$env:NUGET_PACKAGES = Join-Path $PWD 'packages'
dotnet build Probe.csproj -c Release -p:UseAppHost=false
foreach ($version in 8,9,10,11) {
    dotnet "bin/Release/net$version.0/Probe.dll" @fixture
}
$env:OS = "Windows_NT"
dotnet publish Probe.csproj -c Release -f net11.0 -r win-x64 -p:TargetFrameworks=net11.0 -p:PublishAot=true -o native
dotnet publish Probe.csproj -c Release -f net11.0 -r win-x64 -p:TargetFrameworks=net11.0 -p:PublishAot=true -p:IlcInstructionSet=x86-64-v3 -o native-v3
./native/Probe.exe @fixture
./native-v3/Probe.exe @fixture
```

Windows JIT 8.0.30、9.0.19、10.0.11、11.0.0 和 AMD Linux JIT 8.0.34、9.0.23、10.0.16、11.0.1 均通过。Linux 8–10 从已有运行时包建立私有运行时目录。Linux 的 RID 为 `linux-x64`，运行文件名为 `Probe`。两端 .NET 11 默认 AOT 产物均报告 AVX2、FMA 为 false，通用图预算 53,538,915 B，检测通过。两端 `x86-64-v3` 的 AOT 产物均报告 AVX2、FMA 为 true，使用 46,161,059 B，检测结果与 JIT 一致。选用此目标需部署 CPU 支持 x86-64-v3 指令集。

原始数据位于 `artifacts/kernel`。`ablation.csv`、`ablation-layers.csv` 汇总三轮对照，每个子目录包含 `iterations.csv`、`layers.csv`、`fused.csv`、`nodes.csv`、`graph.json`、`parity.csv`、`environment.json`、输出张量及哈希，首轮另含 `kernels.asm`。`compat` 存放修复后的本地包、清单、构建和 12 组消费记录，`compat-direct-check` 存放额外的 40 MiB 最终框检查。`compat-t1`、`compat-t2-low` 保留两组复测输出。`verified` 和 `direct-check` 保存消融版本的对应记录。
