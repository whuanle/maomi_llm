# JevOS 四能效核并发与投影成本

本轮保留生产内核和共享队列。8 路首轮吞吐提高 10.3%，每题 CPU 时间只缩短 0.4%，平均占核从 3.07 升至 3.37。8 路复测吞吐提高 8.4%，每题 CPU 时间缩短 1.2%。32 路首轮吞吐反而下降 18.1%，端到端 P95 增长 22.5%。交换顺序复测后，32 路吞吐提高 19.8%，同时平均占核由 2.72 升至 3.20，收益无法稳定复现。单路吞吐下降 8.8%，超过允许回退 5% 的上限。整机同时运行其他任务，不能把所有变化归因于内核。

## 同题 HTTP 对照

Windows x64、i5-13600KF、.NET 11 Release JIT。指定逻辑 CPU 12、13、14、15，服务设置 `DOTNET_PROCESSOR_COUNT=4`，关闭分层编译，Python 客户端使用其他核心。显式启用 INT8，关闭常驻预打包，保留原有临界概率回退。4 个工作者共享 4 个计算许可，队列容量 32，压测等待上限为 60 秒。基线是 `d7aa3d8`。只替换候选进程中的三个 JevOS 程序集。

[community-100](COMMUNITY-100.md) 第一轮题单依次分给 v4 Q8、v4 Q4 和 v5 Q8，三个模型分别处理 34、33、33 题。每个进程先给每个模型预热 3 题，正式测试按 8、32、1 路顺序运行。复测先候选后基线，重启服务，使用同题单前 60 题，每个模型各 20 题，依次运行 32、8 路。每个客户端收到响应后立即发下一题。两批样本数量不同，分别配对比较。端到端延迟包含 HTTP 往返。P95 是按耗时从小到大排序的第 95 或 57 个请求。

| 题数 | 客户端 | 成功请求/秒 | 变化 | P95 ms | 变化 | 排队 P95 ms | CPU ms/题 | 平均占核 | 峰值工作集 MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 1 | 0.991 → 0.904 | -8.8% | 2194 → 2367 | +7.9% | 0.015 → 0.016 | 2647.7 → 2636.6 | 2.62 → 2.38 | 1561 → 1567 |
| 100 | 8 | 1.218 → 1.343 | +10.3% | 10120 → 9328 | -7.8% | 5690 → 4682 | 2519.7 → 2508.9 | 3.07 → 3.37 | 1559 → 1566 |
| 100 | 32 | 1.264 → 1.035 | -18.1% | 28146 → 34469 | +22.5% | 24380 → 30510 | 2511.4 → 2625.2 | 3.17 → 2.72 | 1560 → 1567 |
| 60 | 8 | 1.224 → 1.327 | +8.4% | 10984 → 10052 | -8.5% | 4979 → 4641 | 2535.4 → 2505.7 | 3.10 → 3.33 | 1561 → 1559 |
| 60 | 32 | 1.077 → 1.289 | +19.8% | 31131 → 26501 | -14.9% | 26515 → 23277 | 2527.6 → 2479.9 | 2.72 → 3.20 | 1561 → 1559 |

箭头左侧为基线，右侧为第一版候选。变化率使用未舍入数据。[完整 CSV](concurrency-round5.csv) 还列出 P50、P99、逐题扣除排队后的 P95、受控内存及正确题数。工作集每 100 ms 采样。CPU 时间按服务进程的用户态与内核态时间增量计算。四核亲和性限制了可用处理器，其他任务仍共享内存带宽、缓存和功耗。首轮两版压测期间这组核心还运行过构建进程，复测期间没有在这四核主动安排其他测试。短测含收尾阶段，不能代表稳定流量。

首轮 32 路的基线 P95 请求总计 28.15 秒，其中 22.16 秒在等计算名额，占 78.7%。候选对应 34.47 秒，其中 25.15 秒在排队，占 73.0%。8 路这两个比例只有 35.9% 和 33.5%。这些比例按同一请求的 `X-Maomi-Queue-Ms` 计算。单独取排队 P95 会落在其他请求上。当前 32 个客户端中至多 4 个请求能进入推理，光提高队列容量不会降低每题的计算量。

## 计算与打包

[第一版候选](../Decision.Cpu/round5-candidate.patch) 将 Q8 按需打包的临时面板首地址对齐到 32 字节，逐组读取 8 个 Half 缩放因子，转换后统一检查是否有限。每线程临时缓冲区最多多申请 31 字节。Q4 先使用低 8 列的缩放和最小值，再加载高 8 列的因子，保持每个输出通道的 FMA 顺序。两个 Q8 包的常驻预打包需要额外 945 MiB 面板及 32 KiB 管理预算，相当于这组三模型约 2936 MiB 受控内存的 32%，超过 10% 的内存增幅上限。

基线 Q4 的 `JevOsInt8Projection.Multiply` 每算完一组，两个 YMM 累加器都要在寄存器与栈之间来回搬运。第一版调整后，JIT 复用了激活广播寄存器，循环中仍可见两次向栈写入和两次从栈读取。[第二版 Q4 实验](../Decision.Cpu/round5-split.patch) 先对六个输出向量做最小值校正，再统一载入缩放因子做乘加。第二版仅用于探针。

[独立探针](../Decision.Cpu/ProjectionProbe.cs) 固定在逻辑 CPU 12，使用确定性随机输入，每次测 16 列。每个宽度对比 32 块打包数据，并对 1、2、3、32、128、512 行逐字节比较输出，全部一致。测量时分别调用打包与乘加内核，七轮交替先后顺序，表中为每个阶段的中位数，单位为微秒。此处复用同一块托管内存，未测量栈上面板对齐的独立影响。

| 第一版候选 | 输入宽度 | 打包 | 32 行乘加 | 128 行乘加 |
|---|---:|---:|---:|---:|
| v4 Q8 | 1536 | 2.42 → 1.82 | 17.36 → 17.37 | 79.76 → 69.04 |
| v4 Q8 | 2048 | 3.40 → 2.56 | 36.98 → 23.91 | 90.48 → 91.31 |
| v4 Q8 | 4608 | 7.57 → 6.76 | 57.28 → 63.42 | 213.61 → 216.29 |
| v5 Q8 | 1536 | 2.44 → 2.75 | 22.60 → 17.41 | 67.87 → 67.28 |
| v5 Q8 | 2048 | 3.63 → 2.47 | 23.05 → 22.98 | 102.40 → 101.62 |
| v5 Q8 | 4608 | 7.80 → 5.88 | 60.80 → 68.78 | 254.33 → 225.43 |
| v4 Q4 | 1536 | 1.42 → 1.31 | 20.56 → 19.57 | 71.51 → 85.89 |
| v4 Q4 | 2048 | 2.41 → 2.26 | 27.64 → 34.38 | 115.08 → 95.57 |
| v4 Q4 | 4608 | 4.47 → 5.69 | 77.58 → 64.09 | 381.68 → 391.83 |

128 行时，各形状的基线打包仅占打包和乘加两项中位数之和的 1.2%–3.6%。这是内核分项估算，未覆盖模型其他阶段。Q8 的乘加实现与 Q4 的打包实现都未改动，表中相应列仍有明显波动。第二版 Q4 的 JIT 代码从 1428 缩至 1341 字节，消除了循环内的 YMM 栈读写，但 128 行、宽度 1536、2048、4608 的乘加中位数分别变化 +2.6%、−7.8%、+4.1%，不足以支持替换。

## 一致性与服务恢复

840 次 HTTP 请求均返回 200，按模型和题号比较完整 JSON，答案和概率一致。首轮 100 题每组正确 88 题，复测 60 题每组正确 53 题。各场次的计算许可峰值为 4，结束时执行、排队、过期与拒绝计数都为零。三个候选模型的 `int8`、`v4-int8`、`v5-int8` 测试通过，覆盖了临界输入全精度重算、预打包一致性、取消与释放。两份 Q8 实现均在三个宽度上穷举了 Half 编码，63,488 个有限值按位一致，2,048 个非有限值全部拒绝。

[Web 集成测试](../../tests/web_decision_queue.py) 为基线 v4 Q8 和候选三个模型各开一个工作者、一个许可和两个队位。最早的等待者断开后，确认排在后面的长决策请求先于新提交的短分类请求获准。用容量探测时刻和排队时长推算前者的最晚获准时刻，用客户端提交时刻和排队时长推算后者的最早获准时刻。最初将分类放在前面，因分类过短，两次观测区间重叠，无法判定顺序。调整顺序后四组均通过。每组满队拒绝和 100 毫秒超时各一次，均返回 429 和 `Retry-After: 1`。排队与执行中断开、卸载时排队返回 409、重载后答复一致等检查均通过。这项测试验证单许可场景下跨模型 FIFO，不保证多个工作者的响应完成顺序。

## 复现

将本机 `artifacts/decision-round5.zip` 解压到 `artifacts/replay5`。归档包括题单、沿用的第四轮 Web 驱动、测量记录和验证日志，不含模型权重。使用 Python 3.12、psutil 6.0.0。下列命令在含本轮基准脚本的仓库根目录执行，`$models` 为 Web 模型目录。本轮没有修改生产源码，基线与 `d7aa3d8` 相同。从该源码分别应用两份补丁构建独立候选。两份补丁都基于原版 Q4，不能叠加。第一版用于 HTTP，第二版只比较 Q4。

```powershell
$env:DOTNET_PROCESSOR_COUNT = "4"
$env:DOTNET_TieredCompilation = "0"
$bench = "benchmarks/Maomi.LLM.Decision.Latency"
$driver = "artifacts/replay5"
dotnet build src/Maomi.LLM.Web -c Release -o artifacts/base5
git apply benchmarks/Decision.Cpu/round5-candidate.patch
dotnet build src/Maomi.LLM.Web -c Release -o artifacts/candidate5
git apply -R benchmarks/Decision.Cpu/round5-candidate.patch
git apply benchmarks/Decision.Cpu/round5-split.patch
dotnet build src/Maomi.LLM.Web -c Release -o artifacts/split5
git apply -R benchmarks/Decision.Cpu/round5-split.patch
$base = "artifacts/base5/Maomi.LLM.Web.dll"
$candidate = "artifacts/candidate5/Maomi.LLM.Web.dll"
python "$bench/round5.py" $base $models base1 --driver $driver
python "$bench/round5.py" $candidate $models candidate1 --driver $driver --reference base1
python "$bench/round5.py" $candidate $models candidate2 --driver $driver --levels 32 8 --limit 60 --reference base1
python "$bench/round5.py" $base $models base2 --driver $driver --levels 32 8 --limit 60 --reference base1
python "$bench/round5_report.py" "$driver/community-100.json" artifacts/round5 --pairs 2
foreach ($model in "jevos-v4","jevos-v4-q4","jevos-v5") {
    python tests/web_decision_queue.py $candidate $models --model $model --int8
}
dotnet build benchmarks/Decision.Cpu/ProjectionProbe.cs -c Release -o artifacts/probe5
$proc = Get-Process -Id $PID
$mask = $proc.ProcessorAffinity
try {
    $proc.ProcessorAffinity = 4096
    dotnet artifacts/probe5/ProjectionProbe.dll artifacts/base5 artifacts/candidate5
    dotnet artifacts/probe5/ProjectionProbe.dll artifacts/base5 artifacts/split5
} finally { $proc.ProcessorAffinity = $mask }
```

只复核现有数据时，可执行 `python "$bench/round5_report.py" "$driver/community-100.json" "$driver/round5" --pairs 2`。查看 JIT 代码时，设置 `DOTNET_JitDisasm=*JevOsInt8Projection:Multiply` 和独立的 `DOTNET_JitStdOutFile` 文件名。
