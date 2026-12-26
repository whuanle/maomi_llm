# 大模型翻译 CPU 复测

基线 `e7c6d5e950231be8a164a9c569c683d17b966964`。Windows、.NET 11.0.0 Release、AVX2/FMA，禁用分层编译。试验只在基准驱动中启用，三款模型的生产代码、精度、批次原子性、错误和取消行为保持不变。

## 内核诊断

用 [profile.py](../decoder/profile.py) 单独插桩，逻辑 CPU 8–11、两个计算许可。去掉预热后按调优集中最短和最长两句求和，每句预填充后继续执行两步。以下均为毫秒。插桩在完整前向内嵌套记录各阶段，不能把各列再加回前向时间。

| 模型 | 预填充前向 | gate/up | down | 线性注意力 | 后续四步前向 | 其中词表 | 其中线性注意力 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [IndexTranslate](results/IndexTranslate.csv) | 1667.0 | 606.1 | 293.0 | 114.1 | 358.9 | 96.8 | 6.0 |
| [Hy-MT3](results/Hunyuan.csv) | 1470.1 | 679.4 | 328.1 | — | 317.5 | 36.4 | — |
| [PLaMo](results/Plamo.csv) | 860.1 | 386.8 | 193.2 | — | 221.8 | 47.2 | — |

在单个逻辑 CPU 8 上交替测现有内核和候选，首轮预热，逐位检查输出。以下结果与正式调度对照分开解释。

- [双列 BF16 投影](kernels/Kernel.cs) 用一次 16 元素读取和 64 位通道重排还原两个八元素向量，多行共用权重。保留原 FMA 累加顺序、全长或每 256 个元素的归约。对 1/2/3 行、四种尺寸和两种归约方式各跑八轮。所有结果逐位相同，[基线耗时中位数除以候选耗时中位数](results/projection.csv) 为 0.719–0.823，全部变慢。2048 × 32768 只模拟一段词表。
- [线性注意力](kernels/State.cs) 把 128 × 128 的递归状态按 16 个特征分块，同一块完成 K 和 Q 两遍计算再进入下一块。对 1、16、288 个头各跑十二轮，每轮合计 576 个头，状态和输出全部逐位相同。[耗时中位数](results/state.csv) 分别从 2.158、2.455、5.551 ms 变为 2.079、2.418、7.105 ms。288 头对应 18 层的工作集，这一档有明显回退。该项短测与调度试验共用机器、使用不同 CPU。

## IndexTranslate BF16 调度对照

使用 [FLORES dev 英译中](../reference/data/dev.en-zh.jsonl) 的五组各 20 句，按 20261223 打乱。两档独立进程各预热另外十句，先 FIFO 后限等待分组，固定 CPU 0、2、4、6，计算许可 4，8 个闭环客户端，一个运行时工作线程。默认贪心生成，上限 160 个词元，包含 EOS。其他 CPU 上还有开发、构建和短测，共用内存带宽。只测一轮，不能排除时段和负载波动。

驱动以单个队列模拟闭环。开始时八个客户端各提交一句，每批按已到达的请求最多取三句，整批完成后对应客户端立即补位，不等待新输入。FIFO 严格按到达顺序。候选在入队时计算完整提示长度，这项成本计入总耗时。等待批次数达到 `floor((客户端数 - 1) / 3)` 的请求先按顺序选取，空位用能使本批最长与最短提示长度差最小的组合填满。平手时先按相对最长提示的总长度差、再按输入序号和选择。模型批内仍按原始请求顺序提交。结果按请求序号写回，批次之间允许重新排序。此策略只用于有效请求的实验，未接入 Web 或公开 API。

| 指标 | [FIFO 三行](results/index.8.fifo.json) | [限等待分组](results/index.8.bounded.json) |
|---|---:|---:|
| 完整成功数 | 100 | 100 |
| 句/s | 0.832 | 0.800 |
| 整句 P95，秒 | 12.00 | 13.28 |
| 每成功句 CPU，ms | 4249 | 4435 |
| 峰值工作集，MB | 4465 | 4484 |
| 批内最大生成长度之和，含 EOS | 1180 | 1116 |
| 最多等待批次 | 2 | 2 |

[逐项审计](results/quality.json) 的提示和生成 ID、译文、长度、状态和强制终止标志相同。两档 BLEU 42.03、chrF 35.68。失败、空串和长度截断均为零。吞吐下降 3.9%，整句 P95 增长 10.7%，不启用候选。步数下降 5.4% 没有转化为端到端收益。

[时间轴](results/time.json) 使用流式事件消费端的计时，首个和最后一个真实 ID 均不含空行占位符 -1。原始结果中 sent、admitted、first、last、delivered 是相对本轮开始的毫秒数。生成区间为首个 ID 到最后一个 ID，包含 EOS。首 ID 时间从入队开始；prefill 字段从提交开始，包含等待同批前序行预填充的时间。每列独立计算最近秩 P95，不能把各分位数相加。单位为秒。

| 调度 | 排队 | 首 ID | 生成 | 最后一个 ID 到整批交付 | 最短组整句 |
|---|---:|---:|---:|---:|---:|
| FIFO | 8.87 | 9.25 | 3.65 | 2.19 | 11.34 |
| 限等待 | 9.51 | 10.10 | 3.87 | 2.06 | 12.48 |

## 回归与复现

三款 BF16 模型的 `--batch` 测试均通过。新增长句夹在两条相同短句之间的场景，覆盖先完成行退出、KV 隔离、重复请求、逐步 ID 和返回顺序。原有取消、第二条预填充失败、回滚、重试和资源释放检查继续通过。

在仓库根目录执行下列命令。需要本地已验证的模型及带 SacreBLEU 2.5.1 的 Python 环境。输出目录必须全新。其他模型使用 `--model hunyuan` 或 `--model plamo`，单句与三行对比可传 `--clients 1 8 32 --policy single fifo bounded`。正式结果仅包括表中列出的运行，未覆盖三模型全并发矩阵、双向完整 devtest、多轮交替、Web 混排和长时间运行。

```powershell
$r = "benchmarks/Translation.Cpu/round6"
$base = "benchmarks/Translation.Cpu"
$env:DOTNET_TieredCompilation = "0"
$env:DOTNET_PROCESSOR_COUNT = "4"
$env:MT_MODELS = "G:/models/maomi-bench"
$env:MT_ASSETS = "F:/workspace/maomi_llm/artifacts"
dotnet build "$r/Timeline.csproj" -c Release --artifacts-path artifacts/timeline -o artifacts/time-out -p:NuGetAudit=false
python -B -X utf8 "$r/timeline.py" artifacts/time-out/Timeline.dll artifacts/formal-index --mask 85
$a = "artifacts/formal-index/index.8.fifo.json"
$b = "artifacts/formal-index/index.8.bounded.json"
python -B "$r/audit.py" $a $b
python -B -X utf8 "$base/reference/score.py" "$base/reference/data/dev.en-zh.jsonl" $a $b --round 0 --out artifacts/quality.json
(Get-Process -Id $PID).ProcessorAffinity = 3840
python -B -X utf8 "$base/decoder/profile.py" artifacts/mt-stage --models $env:MT_MODELS --mask 3840
dotnet build "$r/kernels/Kernel.csproj" -c Release --artifacts-path artifacts/km2 -o artifacts/km2-out -p:NuGetAudit=false
(Get-Process -Id $PID).ProcessorAffinity = 256
dotnet artifacts/km2-out/Kernel.dll > artifacts/projection.csv
dotnet artifacts/km2-out/Kernel.dll --state > artifacts/state.csv
(Get-Process -Id $PID).ProcessorAffinity = 3840
$families = @{ Plamo = "plamo-3-translate-0.8b"; Hunyuan = "hy-mt3-1.8b"; IndexTranslate = "index-translate-2b" }
foreach ($name in $families.Keys) {
    dotnet run -c Release --project "tests/Maomi.LLM.$name.Tests" -- --batch "$env:MT_MODELS/$($families[$name])"
}
```
## 单行与三行的业务短句回归

从 [business.en-zh.jsonl](../reference/data/business.en-zh.jsonl) 取正文最短的八条，以独立预热集最短一句预热。每档启动新进程，八客户端一次提交八个请求。按模型分别比较单行、FIFO 三行、限等待三行的提示和生成 ID、文本、强制终止和请求状态。[原始报告](results/smoke/) 共 72 次请求，全部成功，同一模型内逐条一致。

| BF16 模型 | 单行生成总长度 | FIFO 批内最大长度之和 | 限等待批内最大长度之和 |
|---|---:|---:|---:|
| IndexTranslate | 59 | 33 | 31 |
| Hy-MT3 | 58 | 31 | 29 |
| PLaMo | 83 | 43 | 40 |

本组只核对输出与生成步数。IndexTranslate 初始使用 CPU 8–11，运行中为了避开另一组任务调整过进程亲和性，元数据只保留启动配置。其余模型固定 CPU 8–9。短句结果不能代替完整语料的性能或质量测试。

```powershell
$r = "benchmarks/Translation.Cpu/round6"
foreach ($name in "index","hunyuan","plamo") {
    $mask = if ($name -eq "index") { 3840 } else { 768 }
    $out = "artifacts/smoke-$name"
    python -B -X utf8 "$r/timeline.py" artifacts/time-out/Timeline.dll $out --model $name --mask $mask --split business --smoke --policy single fifo bounded
    python -B "$r/audit.py" "$out/$name.8.single.json" "$out/$name.8.fifo.json" "$out/$name.8.bounded.json"
}
```

## GGUF 分组回归

[逐句结果](results/gguf/)包含每组两份报告。离线复核可在下面循环中把 `$folder` 设为 `"$r/results/gguf"` 并跳过生成步骤。审计会拒绝空集、任何失败、输入清单或驱动摘要不一致，以及源语言、目标语言、分组和完整输出不同。加载时长允许变化。

三款翻译模型各测 Q8_0、Q4_K、Q4_K_M，使用八条独立业务短句、八客户端、FIFO 与限等待分组各一次。[九组对照](results/gguf.csv) 共 144 次全部成功。同一权重下按原请求顺序核对来源、状态、所有输出字段与错误，完全一致。每组摘要取 Python 的 `json.dumps([(r["id"], r["source"], r["output"]) for r in report["results"]], sort_keys=True).encode()` 的 SHA-256。不同量化之间的译文可能不同。短测含不同机器负载，适合核查输出与调度顺序，无法据此判断吞吐优势。

在仓库根目录使用前文的 Timeline 构建。先在 `benchmarks/Translation.Cpu/run.py` 确认 WEIGHTS 指向本机量化文件。每次运行使用新的输出目录。

```powershell
$r = 'benchmarks/Translation.Cpu/round6'
$dest = Join-Path 'artifacts' ('gguf-' + [guid]::NewGuid())
foreach ($model in (Import-Csv "$r/results/gguf.csv").model) {
    $folder = Join-Path $dest $model
    python -B -X utf8 "$r/timeline.py" artifacts/time-out/Timeline.dll $folder --model $model --split business --smoke --mask 768 --policy fifo bounded
    if ($LASTEXITCODE) { throw $model }
    python -B "$r/audit.py" "$folder/$model.8.fifo.json" "$folder/$model.8.bounded.json"
    if ($LASTEXITCODE) { throw $model }
}
```
