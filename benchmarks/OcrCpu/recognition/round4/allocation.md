# 分配计数与单核取消复查

## 基线与空循环

Windows x64、i5-13600KF，.NET 11 Release。基线 d7aa3d8，测试进程可见 4 个逻辑处理器，亲和性 0x500，开启分层编译。每轮用新进程，运行时库没有改动。

| 运行条件 | translation | all |
|---|---:|---:|
| 基线默认设置 | 8/12 轮通过 | 3/5 轮通过 |
| 同一二进制，DOTNET_gcConcurrent=0 | 15/15 | 5/5 |

基线四次翻译专项失败分别测到 8,168、3,488、1,360、120 字节。全套失败涉及 OCR 重复列与 BF16 投影。在临时诊断版的测量区间外比较 GC.CollectionCount(0/2) 和 JitInfo.GetCompiledMethodCount()，首组 14 次翻译中 5 次分配差值非零，这些区间内三个计数增量均为零。这不能排除已开始的后台回收在测量期间结束。

独立 [AllocationProbe](Program.cs) 没有运行库或模型依赖。用循环分配大数组制造回收压力，在每次读数前先完成大小数组分配。两个线程分配计数采样点之间只调用 Stopwatch.GetTimestamp 等待约 2 毫秒。区间外记录 GC.CollectionCount(0) 和最近一次完成的后台 GC 索引。

| DOTNET_gcConcurrent | 500 次测量中差值非零 | 最大字节差 | 期间 GC 启动计数变化 | 后台 GC 完成索引改变 |
|---|---:|---:|---:|---:|
| 1 | 36 | 7,680 | 0 | 49 |
| 0 | 0 | 0 | 0 | 0 |
| 1 | 46 | 7,680 | 0 | 67 |
| 0 | 0 | 0 | 0 | 0 |

空循环说明即使没有模型调用，计数也会受后台回收环境影响。没有逐对象跟踪，尚不能把之前每一次失败都归因于 GC。

## 测试改动

1. BF16 投影测试复用最大输入和权重数组，各形状保留精确长度的切片，仍以相同的随机序列逐元素填充。仅采用此改动、仍开启后台回收时，翻译专项 10/10 轮通过。
2. Runtime.Tests 和链接相同张量测试的 CoreOnly.Tests 可执行项目将 ConcurrentGarbageCollection 默认为 false，沿用 WattFlash.Cpu.Tests 的测试方式。生产包和模型性能驱动均未修改此配置。全部零分配断言保持原值，未添加自动重试。独立测试后台回收下的行为时，可另建输出目录并传入 `-p:ConcurrentGarbageCollection=true`。
3. 限定单个逻辑核时，Softmax 取消测试中的工作线程可能完成整个写入阶段，观察线程才被调度。旧的 200 万元素在逻辑核 10 上 8 轮全套有 7 轮未捕获取消。保持看到第一个写入再发出取消的条件，并检查异常和末尾哨兵，将轴长度增至 800 万，两个数组的合计载荷由约 15.3 MiB 增至 61.0 MiB。测试仍依赖实际线程调度。

新配置在逻辑核 10 上单独运行张量变换 6 次，均为 24/24。逻辑核 8 上全套分层编译开启 8 次、关闭 4 次，均为 343/343。翻译 12 轮和 OCR 内核 8 轮各自全部通过。测试期其他核心同时运行模型基准。

集成时 CoreOnly.Tests 首次仍使用默认后台 GC，packed-expanded-input-panels-and-fallback 报告 5,656 字节，204/205 项通过。同步两个测试程序的配置后，逻辑核 8 和 10 上交替开关分层编译各三次，CoreOnly 205/205 和 Runtime 343/343 均连续六次通过。之后另补空输入保护及投影预热零分配断言。

## 复测命令

~~~powershell
(Get-Process -Id $PID).ProcessorAffinity = 0x500
$env:DOTNET_PROCESSOR_COUNT = 4
$env:DOTNET_TieredCompilation = 1
$r = 'benchmarks/OcrCpu/recognition/round4'
dotnet build "$r/AllocationProbe.csproj" -c Release -o artifacts/spin
foreach ($mode in 1,0,1,0) {
    $env:DOTNET_gcConcurrent = $mode
    dotnet artifacts/spin/AllocationProbe.dll
}
Remove-Item Env:DOTNET_gcConcurrent
$t = 'tests/Maomi.LLM.Runtime.Tests'
dotnet build $t -c Release -o artifacts/check
(Get-Process -Id $PID).ProcessorAffinity = 0x100
foreach ($mode in 1,0) {
    $env:DOTNET_TieredCompilation = $mode
    foreach ($suite in 'translation','ocr-kernels','tensor-transforms','all') {
        dotnet artifacts/check/Maomi.LLM.Runtime.Tests.dll --suite $suite --fixtures tests/fixtures
        if ($LASTEXITCODE) { throw $suite }
    }
}
~~~
