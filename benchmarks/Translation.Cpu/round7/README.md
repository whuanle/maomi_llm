# IndexTranslate BF16 独立请求连续批处理

四个能效核、8 个独立客户端的三轮分层短测中，完整译文吞吐中位数从 0.222 变为 0.271 句/秒（+21.9%），整句 P95 中位数从 44.58 变为 32.70 秒（-26.6%）。三轮共 90 次请求，覆盖 40 条不同原文，均成功且逐词元一致。

## 如何交付

[上一轮](../round6/README.md)在整批交付后才接收后续请求。本轮比较两种独立客户端实际收发完整译文的方式。每个客户端同时最多有一条请求，收到完整译文后才会提交下一句。所有客户端共用一个有界 FIFO 通道，计时从客户端准备入队到收到结果，包含排队、分词、预填充、解码、清理文本与任务通知。

- **fifo** 最多取三句，使用原公开批量会话，剩余单句调用单句会话。整批成功后才向客户端返回结果。原接口的失败和取消仍回滚整批。
- **rolling** 只用于独立请求。沿用模型的预填充、三行解码、词元选择和文本清理。每次生成 EOS 后复制该行的完整结果，唤醒对应客户端，清空并释放该行的递归状态。下一步可立即装入另一条请求。其他行沿用自己的 KV 偏移和递归状态。队中请求先到先服务。
- **缓存边界** 沿用三个 671 词元序列的空间，每次写入只追加。已有行预留所有可能的后续解码输入，新行按完整 512 个提示词元和最多 159 个解码输入预留。剩余空间不足就完成在途请求，再重置缓存。一次缓存从启用到重置的过程称为窗口。预填充和解码之间检查取消，单行取消及分词失败不影响其他行。底层模型或运行时故障仍可终止同一窗口内未完成的请求。该实验未接入 Web，也不改变正常构建的运行库。

## 测量口径

基线提交 `1def77228e75dbdb84cb197115551c37a517e3dc`。Windows x64、i5-13600KF、逻辑 CPU 16–19（四个能效核）、.NET 11 Release JIT、关闭分层编译。两条路径在同一个驱动和程序集内选择，每次测量新启进程。固定 4 个计算许可、1 个专用工作线程、8 个客户端，最多 3 行同时解码。其他核心有并行任务，共享内存带宽和整机功耗。与上一轮绑定的性能核和驱动不同，不能跨轮比较速度。

FLORES dev 英译中，五个长度组随机各选 3 句，每轮 15 句，重排后同序配对。预热集另选最短三句，排除加载和预热。按 AB、BA、AB 顺序运行，三轮种子分别为 20261224、20261225、20261226。每轮重新抽样，跨轮可能重复。吞吐为成功句数除以整轮墙钟时间。端到端 P95 取最近秩，15 句时恰好是最慢一句，仅供诊断。排队从入队至该策略接纳，FIFO 按整批接纳，连续批处理按单行接纳。进程 CPU 时间按成功句均摊，内存是含加载和预热的进程峰值工作集。输出原始计时单位为 ms。

| 种子 | 调度 | 句/秒 | P50 秒 | P95 秒 | 排队 P95 秒 | CPU ms/句 | 占核 | 峰值 MiB | 解码步 | 补位 | 提前再提交 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20261224 | fifo | 0.216 | 32.65 | 45.35 | 37.88 | 10757 | 2.33 | 3933 | 178 | 0 | 0 |
| 20261224 | rolling | 0.301 | 21.70 | 30.73 | 21.71 | 9705 | 2.92 | 3948 | 141 | 12 | 7 |
| 20261225 | rolling | 0.271 | 22.29 | 32.70 | 22.29 | 10078 | 2.73 | 3971 | 160 | 12 | 7 |
| 20261225 | fifo | 0.222 | 32.92 | 44.58 | 32.92 | 9594 | 2.13 | 3915 | 169 | 0 | 0 |
| 20261226 | fifo | 0.249 | 23.63 | 37.70 | 24.88 | 9479 | 2.36 | 3933 | 163 | 0 | 0 |
| 20261226 | rolling | 0.259 | 27.81 | 42.13 | 26.47 | 7642 | 1.98 | 3968 | 126 | 12 | 7 |

解码步数统计整次前向调用，预填充产生的首个 ID 不计入。补位指同一窗口已接纳过三条请求，且仍有至少一行在解码时接纳新请求。提前再提交指客户端收到完整译文后提交新请求，且此前窗口随后又接纳了请求。该计数从逐客户端时间线推导，不能用提前标记 EOS 时间替代。

每句 CPU 时间中位数从 9594 变为 9705 ms（+1.2%），解码步数中位数从 169 变为 141（-16.6%）。三轮吞吐分别提升 39.2%、21.9%、3.8%。前两轮整句 P95 分别下降 32.3%、26.6%，最后一轮反而升高 11.75%。平均占核的三轮中位数从 2.33 升至 2.73，最后一轮则从 2.36 降至 1.98。吞吐和整句 P95 的中位数都达到 10% 改善目标，但各轮表现不稳定。机器有并行负载，无法把所有墙钟时间改善归因于动态补位。连续批处理每轮均在一个窗口内处理 15 句，未触发容量不足时的排空重置。

另用种子 20261223 做了[首轮筛选](pilot/config.json)，两种策略各运行 15 句。解码步数从 165 降到 141，平均占核从 2.07 升到 3.02。该轮不计入上表及三轮中位数。

## 正确性与局限

每条结果均按 ID 核对[上一轮相同权重的 FIFO 参考](../round6/results/index.8.fifo.json)，逐项比对全部提示及生成 ID、译文、提示长度和强制终止标记，并检查缓存计数等于词元总数减一。[独立测试](Tests.cs)同时送入正常、空白、已取消和预填充后取消的请求，多次复用槽位，核对其他行与单句参考一致，再验证公开批量接口遇错时整批无输出、缓存回滚。驱动退出前检查受控预算、会话数和计算许可归零。

本轮只筛选 IndexTranslate BF16 的八路闭环。未验收单路回退、完整 devtest、反方向、GGUF、其他模型、Web 分发和取消、长时间负载及机器独占的性能。保留原有发布路径。诊断代码只在下面的隔离构建中编译进模型程序集。

## 复现

需要对应的原始 Safetensors 权重及同目录配套文件、.NET 11、Python 3.12、psutil 6.0.0。模型摘要及输入、驱动、模型程序集、原始输出摘要见 [config.json](results/config.json)。输入清单和输出 JSON 统一用 LF 换行后计算摘要。完整结果见 [results.csv](results.csv)。只复算时从仓库根执行 `python -B benchmarks/Translation.Cpu/round7/audit.py benchmarks/Translation.Cpu/round7/results`。

```powershell
$r = "benchmarks/Translation.Cpu/round7"
$inject = (Resolve-Path "$r/Experiment.targets").Path
$weights = "G:/models/maomi-bench/index-translate-2b/model.safetensors"
$driver = "artifacts/mt7-out/Round7.dll"
(Get-Process -Id $PID).ProcessorAffinity = 983040
$env:DOTNET_PROCESSOR_COUNT = "4"
$env:DOTNET_TieredCompilation = "0"
dotnet build "$r/Round7.csproj" -c Release "-p:CustomAfterMicrosoftCommonTargets=$inject" --artifacts-path artifacts/mt7 -o artifacts/mt7-out -p:NuGetAudit=false -p:UseSharedCompilation=false -m:3
if ($LASTEXITCODE) { throw "build" }
python -B "$r/run.py" $driver $weights artifacts/mt7-pairs --seed 20261224 --rounds 3 --per-band 3
if ($LASTEXITCODE) { throw "paired run" }
python -B "$r/run.py" $driver $weights artifacts/mt7-pilot --seed 20261223 --rounds 1 --per-band 3
if ($LASTEXITCODE) { throw "pilot" }
dotnet $driver $weights artifacts/mt7-pilot/20261223.dev.jsonl artifacts/mt7-pilot/20261223.warmup.jsonl test 8
if ($LASTEXITCODE) { throw "isolation" }
python -B "$r/audit.py" artifacts/mt7-pairs
python -B "$r/test_audit.py"
```

运行目录必须是新路径。需要长测时可将 `--per-band` 调到 20。亲和掩码按本机拓扑调整。
