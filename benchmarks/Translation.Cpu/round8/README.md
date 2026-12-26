# IndexTranslate BF16 连续批处理的缓存排空与复用

八个客户端、每轮 40 句的两组配对中，连续批处理相对 FIFO 的合并吞吐从 0.1782 提高到 0.2052 句/秒（+15.18%），整句 P95 从 57.32 降至 54.87 秒（−4.27%）。两轮都实际经历了两次缓存排空与重置，160 条结果的全部词元与译文均和参考一致。P95 改善未达到 10% 目标，保留现有生产路径。

## 双轮对照与追加测试

基线 `d7aa3d8356dd3d7d8a9044cf4047d80b2688ec01`。用[上一轮驱动](../round7/Program.cs)和同一份原始 BF16 Safetensors 权重，比较公开批量会话的 FIFO 调度和独立请求的连续批处理 rolling。八个客户端各自收到整句后才继续投递，共用一个容量为八的 FIFO 队列。一个专用运行时工作线程，最多三行同时解码。FIFO 等待整批返回，rolling 在单行到达 EOS 时立即交付并允许补位。两者都从提交开始计时，包括排队、分词、预填充、解码和完整译文送达。

每轮从 FLORES dev 英译中五个长度组各抽八句，按同一顺序配对运行。两轮合计 80 个输入位置，覆盖 63 条不同原文，每个进程另取三句预热，排除加载和预热时间。顺序为 FIFO、rolling、rolling、FIFO。整句 P95 采用最近秩，每组 40 条取第 38 条。吞吐取完整成功句数除以整轮墙钟时间，CPU 取进程 CPU 时间除以成功句数，占核取进程 CPU 时间除以墙钟时间。分配是托管分配总量按句均摊，峰值工作集包含加载和预热。

下表按实际执行顺序排列。最后两行 compact 为两次追加筛选，未计入两轮汇总。

| 种子 | 调度 | 句/秒 | P50 秒 | P95 秒 | 排队 P95 秒 | CPU ms/句 | 占核 | 分配 MiB/句 | 峰值 MiB | 解码步 | 窗口 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20261227 | fifo | 0.1867 | 36.41 | 56.17 | 39.12 | 9850 | 1.84 | 21.79 | 3947 | 482 | 14 |
| 20261227 | rolling | 0.2092 | 35.79 | 53.03 | 39.47 | 9771 | 2.04 | 21.74 | 4122 | 445 | 3 |
| 20261228 | rolling | 0.2014 | 36.00 | 55.37 | 41.66 | 9650 | 1.94 | 21.74 | 4075 | 416 | 3 |
| 20261228 | fifo | 0.1704 | 46.82 | 57.32 | 40.82 | 9921 | 1.69 | 21.81 | 4024 | 453 | 14 |
| 20261228 | compact | 0.2536 | 27.68 | 44.76 | 31.21 | 9276 | 2.35 | 2.05 | 3847 | 366 | 2 |
| 20261227 | compact | 0.2785 | 25.39 | 38.67 | 29.61 | 8513 | 2.37 | 2.06 | 3864 | 367 | 2 |

首轮和次轮的吞吐分别提高 12.03%、18.21%，P95 分别下降 5.59%、3.39%，排队 P95 却分别升高 0.89%、2.06%。合并两轮时，每种策略取 80 句除以两次计时之和计算吞吐，将 80 条延迟一起排序取第 76 条计算 P95。总解码步数从 935 降至 861（−7.91%），每句 CPU 从 9886 降至 9711 ms（−1.77%），平均占核从 1.76 升至 1.99。吞吐改善中有相当一部分来自更多 CPU 时间能在同一秒内并行执行。两轮 rolling 的峰值工作集均高于 FIFO。

Windows x64，i5-13600KF，.NET 11.0.0 Release JIT，禁用分层编译。所有计时进程及其子进程固定在逻辑 CPU 16–19，`DOTNET_PROCESSOR_COUNT=4`，计算许可上限 4。其他核有并发任务，共享内存带宽、整机功耗和温度限制。占核会随时段变化。

## 缓存复用

每个窗口共 2013 个 KV 位置，只追加写入。旧策略为新请求预留 512 个提示位置和最多 159 个解码输入。每行预填充已经给出第一个生成 ID，最后一个生成 ID 不会再写入缓存。即使在途行尚未生成结束，也必须为其保留所有可能的后续输入。因此窗口接近写满时，连续批处理会逐步退到两行、单行，直至可以重置。

[回放程序](replay.py)用每条实际提示长度和生成长度逐步重建调度。每次接纳都核对窗口编号、同批在途行数、先后次序，并检查总解码步数与驱动记录一致。窗口内的分宽度步数和缓存用量来自重建。[逐窗口明细](windows.csv)中，前两组 rolling 都在第 17 句和第 34 句后排空，随后复用同一会话。首组前两窗分别写入 1405、1375 个位置，剩余 608、638 个，均装不下旧策略要预留的 671 个位置。

## 进一步筛选

[compact](../round7/Rolling.cs) 保持原有缓存大小。当剩余空间不足以承诺完整 671 个位置，单一读端先查看队首并分词，按实际提示长度再加 159 个位置判断能否接纳。放不下时保留队首，只缓存本窗口所需的长度，等其他行结束再判断。窗口重置无需把队首移回队列。同时启用模型现有的线性状态池，最多保留三对清零后的数组。队首预分词发生在出队时间戳之前，因此排队分位数包含少量分词时间，端到端口径一致。

对同一份 100 句参考输出，用 Python 3.12 的 `random.Random(seed).sample` 从 20261227 起连续打乱 1000 次，假设队列持续有请求。按实际提示长度预留后，窗口数中位数从 6 降至 5，解码步数中位数从 1063 降至 1003。988 种顺序减少步数，1 种持平，11 种增加。回放只比较调度工作量。正式两组输入的回放分别预测 445→367 和 416→366 步，取预测改善较小的第二组追加一次真实筛选。

20261228 追加筛选的 40 句全部与参考逐词元一致。相对同组 rolling，compact 首窗从 17 句扩展到 22 句，缓存写入从 1391 增至 1822 个位置，整轮由三窗降至两窗。解码步数从 416 降至 366，三行同时解码的步数从 243 增至 281。每句托管分配从 21.74 降至 2.05 MiB（−90.57%），每句 CPU 从 9650 降至 9276 ms（−3.88%）。

该组吞吐从 0.2014 增至 0.2536 句/秒（+25.96%），整句 P95 从 55.37 降至 44.76 秒（−19.17%）。同时平均占核从 1.94 升至 2.35。追加进程的运行时段不同，只有一个顺序，两项优化一起启用，无法从这一组数据分离各自的耗时贡献。需要多轮交替对照并分别关闭状态复用或按实际长度预留，才能判断效果能否稳定复现。

随后使用相同的驱动、程序集及权重对首组 20261227 追加复测。40 句逐词元、译文与参考一致。首窗接纳 22 句，使用 1842 个位置，总解码步数 445 → 367。每句托管分配 21.74 → 2.06 MiB（−90.54%），CPU 时间 9771 → 8513 毫秒（−12.88%），吞吐提高 33.11%，P95 降低 27.08%。平均占核从 2.04 升至 2.37。两次 compact 均晚于 FIFO 和 rolling，且后一次运行时其他专项陆续结束，不能视为随机轮换的同负载对照。

## 验证和适用范围

双轮与追加筛选共 240 条结果，均按原文 ID 与[同一模型的 FIFO 参考](../round6/results/index.8.fifo.json)逐一核对提示和生成词元、译文、提示长度、强制终止标记、缓存长度。核查每个客户端等前一条返回后再提交，检查分组、步数、补位、窗口容量和文件摘要。[完整原始记录](results/config.json)、[第二组追加摘要](results/compact.json)、[首组追加摘要](results/20261227.compact.config.json)和[汇总 CSV](results.csv)可独立复算。

[隔离测试](Program.cs)使用真实模型，将最大生成数设为 2 以便精确控制容量。单句参考的短、长提示分别为 34 和 51 个词元，均触发强制 EOS。测试把物理 KV 容量设为 122，六条长短交错请求依次分为 3、2、1 条，第一窗恰好写满，两次重置后仍按原序取得全部结果。另测队满拒绝额外写入、入队前取消、预填充后取消、解码中取消、空白原文、未知语种、超长输入、状态槽位复用。通过故障注入确认已交付的一行仍有效，未完成的在途行收到错误，留在队列中的请求可在下一窗恢复。公开批量会话另测错误与取消时整批无输出、缓存回滚及恢复后顺序。退出时检查会话、计算许可和受控预算归零。

变更仅在隔离基准中编译，生产库与原子批量会话保持原状。未覆盖单客户端、完整 devtest、反向翻译、GGUF、其他模型、Web 或长时间服务。两轮短负载不能证明长期 P95 稳定。

## 复现

需要 .NET SDK 11.0.100、Python 3.12.4、psutil 6.0.0、对应权重及配套文件。以下在仓库根执行。已归档的数据可直接复核，不必加载模型。

```powershell
$r = "benchmarks/Translation.Cpu/round7"
$t = "benchmarks/Translation.Cpu/round8"
python -B "$t/screen.py" "$t/results"
python -B "$t/screen.py" "$t/results" --windows
python -B "$t/screen.py" "$t/results" --combined
python -B "$t/replay.py"
python -B "$t/test_replay.py"
python -B "$r/test_audit.py"
```

本次 FIFO 与 rolling 使用基线提交构建的同一程序集。追加筛选使用加入 compact 选项后的隔离构建。当前版本可以一次构建运行三种策略，重跑的程序集摘要和计时会随构建环境变化。输出目录必须是新路径。

```powershell
$inject = (Resolve-Path "$r/Experiment.targets").Path
$weights = "G:/models/maomi-bench/index-translate-2b/model.safetensors"
$out = "artifacts/mt8-run"
$driver = "$out/bin/Round7.dll"
(Get-Process -Id $PID).ProcessorAffinity = 983040
$env:DOTNET_PROCESSOR_COUNT = "4"
$env:DOTNET_TieredCompilation = "0"
dotnet build "$r/Round7.csproj" -c Release "-p:CustomAfterMicrosoftCommonTargets=$inject" --artifacts-path "$out/build" -o "$out/bin" -p:NuGetAudit=false -p:UseSharedCompilation=false -m:3
if ($LASTEXITCODE) { throw "build" }
python -B "$r/run.py" $driver $weights "$out/results" --seed 20261227 --rounds 2 --per-band 8
if ($LASTEXITCODE) { throw "pairs" }
python -B "$t/screen.py" "$out/results" --run $driver $weights
if ($LASTEXITCODE) { throw "screen" }
python -B "$t/screen.py" "$out/results" --seed 20261227 --run $driver $weights
if ($LASTEXITCODE) { throw "screen-20261227" }
python -B "$t/screen.py" "$out/results" --windows
if ($LASTEXITCODE) { throw "windows" }

# 正确性测试不计时，使用两个计算许可。
(Get-Process -Id $PID).ProcessorAffinity = 327680
$env:DOTNET_PROCESSOR_COUNT = "2"
dotnet build "$t/Round8.csproj" -c Release "-p:CustomAfterMicrosoftCommonTargets=$inject" --artifacts-path "$out/build" -o "$out/bin" -p:NuGetAudit=false -p:UseSharedCompilation=false -m:2
if ($LASTEXITCODE) { throw "test build" }
dotnet "$out/bin/Round8.dll" $weights
if ($LASTEXITCODE) { throw "test" }
```
