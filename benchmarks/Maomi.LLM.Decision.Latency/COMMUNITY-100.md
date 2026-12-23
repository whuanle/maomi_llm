# 100 道社区决策题的 CPU 延迟与瓶颈 · 2026-12-22

同一台 i5-13600KF、相同权重和四个固定性能核，JevOS 两个 Q8 在全组的中位延迟领先 llama.cpp 13%–14%，但最长组落后 6%–7%。Q4、Verdict 和 Watt 的长输入差距更大。最长的 20 题分别占 JevOS 全部请求时间的 46% 左右、Verdict 的 59.6%、Watt 的 47.4%。

[逐题结果 CSV](community-100.csv) 按 JevOS 输入长度排序，含来源 ID、领域、标签、三种 token 数、各实现三轮耗时中位数（`_ms`）和第一轮的 Yes 概率（`_yes`）。[分组数据 JSONL](community-100-summary.jsonl) 包含 P50、P95、逐题逐轮配对胜次、概率差、时间占比和资源用量。完整题文可在本机 `artifacts/decision-community-100/community-100.json` 查看，使用文末命令可从固定版本重新生成。

## 四核同题对照

每格为 Maomi / 参考的单请求 P50，单位 ms。按同一批请求的 JevOS 完整提示长度分组，每组 20 题 × 3 轮。JevOS 对照 llama.cpp，另两个模型对照 PyTorch。Verdict 同时列出逐条编码和三条合批，合批会把两个短候选填充到长证据的长度。

| 模型 | 1–89 | 90–110 | 111–192 | 193–320 | 321–511 |
|---|---:|---:|---:|---:|---:|
| JevOS v4 Q8 | 97.25 / 134.24 | 185.35 / 230.51 | 299.05 / 348.44 | 537.08 / 604.35 | 984.25 / 919.90 |
| JevOS v5 Q8 | 97.55 / 136.94 | 181.29 / 233.86 | 298.37 / 344.90 | 536.86 / 571.05 | 989.92 / 931.03 |
| JevOS v4 Q4_K_M | 96.28 / 96.23 | 181.81 / 165.17 | 298.35 / 239.68 | 533.48 / 384.50 | 1001.43 / 622.89 |
| Verdict Small 逐条 | 20.96 / 37.49 | 53.82 / 48.49 | 113.25 / 58.84 | 286.04 / 81.03 | 702.00 / 123.80 |
| Verdict Small 合批 | 20.96 / 21.59 | 53.82 / 36.94 | 113.25 / 55.79 | 286.04 / 101.86 | 702.00 / 172.39 |
| Watt Flash 0.1 | 17.22 / 23.13 | 34.93 / 33.88 | 60.99 / 46.40 | 119.36 / 78.38 | 215.90 / 109.87 |

| 全 300 次请求 | P50 ms（Maomi / 参考） | P95 ms（Maomi / 参考） | Maomi 更快次数 | 平均占用核数 | JevBench / BoolQ 答对数（各 50） |
|---|---:|---:|---:|---:|---:|
| v4 Q8 | 299.05 / 348.44 | 1144.45 / 1027.60 | 247 | 3.82 | 47 / 42 |
| v5 Q8 | 298.37 / 344.90 | 1135.53 / 1038.03 | 246 | 3.81 | 46 / 42 |
| v4 Q4_K_M | 298.35 / 239.68 | 1153.05 / 694.81 | 31 | 3.80 | 46 / 42 |
| Verdict 逐条 | 113.25 / 58.47 | 843.31 / 139.35 | 73 | 1.34 | 29 / 25 |
| Verdict 合批 | 113.25 / 56.47 | 843.31 / 197.71 | 28 | 1.34 | 29 / 25 |
| Watt | 60.99 / 47.05 | 244.39 / 124.77 | 81 | 2.99 | 32 / 37 |

平均占用核数取 Maomi 的进程 CPU 时间除以请求墙钟耗时之和。500 个模型与题目组合在 Maomi 的三轮间概率完全一致。按 Yes 概率 ≥0.5 判定，所有请求与对应参考分类一致。相对 llama.cpp 的最大概率绝对差为 v4 Q8 0.022983、v5 Q8 0.050517、Q4 0.025314，两个编码器相对 PyTorch 最大差小于 0.000002。上述答对数按每题一次计算。特别是 Verdict，用两个候选文本进行二元选择时只答对 54 题，参考实现也给出同样判定。

## 架构与模型层

正式计时之外另开进程，固定相同四核，在启动 3 秒后用 dotnet-trace 的 `dotnet-sampled-thread-time` 采样 6 秒。采样覆盖 v4 Q8 最短和最长组、Q4 和两个编码器的最长组。线程栈采样会计入等待线程，以下用它定位活跃函数，各阶段的精确墙钟占比仍需单独计时。

1. **Verdict 优先调整长证据的并行方式。** [VerdictAttentionWorkers](../../src/Maomi.LLM.Runtime.Decision.VerdictSmall/VerdictAttentionWorkers.cs) 按整条序列派发工作。最长组中，证据和两个候选的序列长度中位数分别为 416.5、15、15。逐题计算证据长度平方占三条序列长度平方和的比例，中位数为 99.75%。这反映全注意力位置对的分布。采样中最突出的模型函数为 `VerdictAttention.TryRun`，并可见 `ThreeRows` 和 `DotProducts`。可优先在包内测试把长序列按注意力头或查询行切分，保留每个查询完整的键和值、原始归一化边界和候选独立性。
2. **JevOS 关注长提示下的多行投影和注意力。** [JevOsProjection](../../src/Maomi.LLM.Runtime.Jev.JevOS/JevOsProjection.cs) 的直接投影覆盖 12–96 行。预热后 K/V 使用全部行，其余多数投影省去固定头的 4 行。v4 Q8 在 90–96、97–100、101–110 的每 token 耗时为 1.88、1.90、1.94 ms，到最长组升至 2.45 ms。最长组 v4 Q8 和 Q4 都在 `JevPanel.Tile`、`JevPanel.Down`、`JevHeadAttention.Run` 采到大量样本。两者的多行计算都会先把权重解码为浮点面板，Q4 节省权重空间，乘加量依旧接近 Q8。优先在 JevOS 包内对照量化多行点积、分块复用与现有浮点路径，逐题核对输出偏差。
3. **Watt 关注注意力归约及投影。** [WattAttention](../../src/Maomi.LLM.Runtime.Decision.WattFlash/WattAttention.cs) 的 `ReduceThree` 每次处理三行时清零 48 个双精度向量，采样中 `ZeroMemoryNative`、`WattProjection.ProjectColumns` 和 `WattAttention.Normalize` 靠前。可先分别测量归约缓冲区初始化、局部窗口和全局层，再验证按向量分块累加与复用的收益。

建议把五个长度组的 P50、P95 和逐题概率一起用于优化回归。优先复测最长组，同时检查短组和 97、101 tokens 附近的变化。仅凭本机这批样本无法确定适用于其他 CPU 的最佳切换阈值。

## 题单

从 [JevBench 公开集](https://huggingface.co/datasets/JevBench/jevbench/tree/cfd3325a6ff0752cda83f799c507ce81c4d0c58d) 和 [Google BoolQ 验证集](https://huggingface.co/datasets/google/boolq/tree/35b264d03638db9f4ce671b711558bf7ff0f80d5) 各抽 50 道英文题。保留来源文字和原始标签，抽样前过滤 JevBench 的 unknown、多选和评分任务。两份源文件按固定版本和 SHA-256 校验，共 1,152 + 3,270 条候选。JevBench 使用 case_id 和 question_key，BoolQ 使用从零开始的验证集行号。题文由脚本从上游生成，数据使用条件见各自数据卡和 [BoolQ 作者说明](https://github.com/google-research-datasets/boolean-questions)。

JevBench 覆盖客服、电商退货、医疗行政、合同、安防、财务、物流、IT 事故、代理日志、教育评分、内容审核和招聘 12 个领域。BoolQ 提供带维基百科段落的自然是非题。没有使用 JevBench 隐藏评测集。本次结果只对应这个按长度和标签重采样的子集。

| JevOS 完整输入 tokens | BoolQ | JevBench | 是 / 否 | 目的 |
|---|---:|---:|---:|---|
| 1–89 | 20 | 0 | 10 / 10 | 短输入 |
| 90–110 | 20 | 0 | 10 / 10 | 90–96、97–100、101–110 分别 6、8、6 题 |
| 111–192 | 6 | 14 | 10 / 10 | 中等长度 |
| 193–320 | 4 | 16 | 10 / 10 | 较长证据 |
| 321–511 | 0 | 20 | 10 / 10 | 其中 6 题达到 449 tokens 以上 |

种子 20261222。按大小写和空白归一化后的问题、证据分别去重。三个模型族读相同的 100 组输入，问题本身为 5–15 个英文单词，证据为 8–382 个单词，按空白划分。长度变化主要来自证据。来源和长度有关联，比较两个语料的准确率、跨组耗时时均应考虑这种分布。本次覆盖共同的英文二元请求，中文、多候选和超过 JevOS 窗口的上下文需要独立题单。

- JevOS 以 v4 Q8 的 `BuildPrompt` 和 `TokenizePrompt` 实测分组，给 llama.cpp 留一个输出位置。三种 GGUF 均核对实际长度和 llama.cpp 的完整 token ID。固定模板、证据和问题合计 35–485 tokens，中位数 152。
- Verdict 对证据和两条候选分别分词，实算合计 45–531 tokens，中位数 180。排除会触发 504 tokens 证据分块的样本，限制每条序列在 512 以内。两题合计超过 512，需要分两步投影。PyTorch 逐条和补齐到最长序列的合批版本均测量，计数均排除填充。分词器配置声明 96 tokens，长样本触发了 Transformers 警告。此处直接调用位置表容量为 512 的 AutoModel，关闭截断，逐题核对了实际计数和概率。
- Watt 按上游 choice 布局，计入标记和分隔符，合计 34–500 tokens，中位数 155。检查指令 ≤256、候选各 ≤64、整包 ≤8192，避免静默截断。两个编码器都用 No、Yes 的候选顺序。

## 测量和复现

Windows x64，i5-13600KF，固定逻辑 CPU 2、4、6、8，.NET 11 Release，关闭分层编译。每种实现和模型组合在常驻进程中串行测量。PyTorch 在同一进程中依次加载模型。三道独立预热题含一条长输入，加载和预热均排除。三轮顺序各自打乱，同一轮所有实现顺序一致。每轮每题一次。P50 取请求中位数，P95 取升序第 ⌈0.95 × N⌉ 个值。每 token 耗时取总耗时除以本实现实际输入 token 数。单进程三轮反映本次机器状态，尾延迟受系统调度影响。

Maomi 计时包含分词、调度、运行和读取概率。llama.cpp 用同一 GGUF，禁用 GPU 和提示缓存，限生成一个 0 或 1，校验 `cache_n=0` 和 `prompt_n`。使用服务端 `prompt_ms`，不计分词和 HTTP。PyTorch 使用同一 Safetensors，CPU FP32，包含分词。模型文件校验值及参考环境见 [README](README.md)。题单生成环境为 Python 3.12、pyarrow 24.0.0、tokenizers 0.22.2、psutil 6.0.0。完整题单文件 SHA-256 为 `23e77bb1225729caa4bfce39061c63072f8d5a184e202a281262a480281cf4a5`。

在仓库根目录执行以下命令，按本地目录和处理器拓扑调整路径与 `--cpus`。首次生成题单会下载两份固定版本数据文件。复测保留同一题单，新增输出目录。

```powershell
$bench = 'benchmarks/Maomi.LLM.Decision.Latency'
$weights = 'G:/models/maomi-bench'
$work = 'artifacts/decision-community-100'
$server = 'artifacts/jevos-reference/llama/llama-server.exe'
$torchPython = 'artifacts/community-reference/venv/Scripts/python.exe'
$vendor = 'artifacts/jevos-inference-migration/20261209-model-expansion-01a25920/reference_vendor'
dotnet build $bench -c Release --artifacts-path "$work/build" -p:NuGetAudit=false -p:MaomiTargetFrameworks=net11.0 -v:q
$dll = "$work/build/bin/Maomi.LLM.Decision.Latency/release/Maomi.LLM.Decision.Latency.dll"
python "$bench/community.py" $dll $weights $work --seed 20261222 --rounds 3
$plan = "$work/community-100.json"
$out = "$work/run"
python "$bench/measure.py" $dll $weights $out --questions $plan --cpus 2 4 6 8 --threads 4
python "$bench/llama.py" $server $weights $out --questions $plan --cpus 2 4 6 8 --threads 4
& $torchPython "$bench/encoders.py" $vendor $weights $out --questions $plan --cpus 2 4 6 8 --threads 4
python "$bench/community_report.py" $plan $out --cases-csv "$work/cases.csv" > "$work/summary.jsonl"
```

