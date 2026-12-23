# PLaMo、Hy-MT3 和 IndexTranslate 的 CPU 诊断

2026-12-23，工作树 `G:\maomi-translation`，分支 `codex/translation-cpu-20261223`，基线 `7217dedb8350288895d013a9f70288f622d6910c`。Windows 11 10.0.26300，Core i5-13600KF，14 核 20 线程，.NET 11.0.0 Release JIT，AVX2、FMA，AVX-512 不可用。权重和诊断 DLL 摘要见 [identities.csv](results/identities.csv)，正式对照的构建摘要随各报告保存。

## 四核、8 个闭环客户端的首轮对照

选取 [FLORES-200 dev 英译中 100 句](../reference/data/dev.en-zh.jsonl)，按种子 20261223 打乱。独立预热 10 句。每个进程固定 CPU 0、2、4、6，禁用分层编译，CPU 许可 4，受控预算 8 GiB。各进程通过 `formal.lock` 轮流使用这组 CPU。原始 BF16 权重直接映射，F32 激活，默认贪心解码，上限 160 个新词元，包含 EOS。共用 Runner 文件名中的 `b2` 仅对 QingYi 生效。三款模型都只有一个候选。

[单句报告](../matrix/) 使用一个工作会话，每次最多使用 4 个线程。[合批报告](results/batch/) 使用一个运行时工作线程，按 FIFO 从 8 个客户端取已到达的最多三条请求。只有一条时直接提交。每批先依次预填充，再为活跃行共享逐步解码投影，已结束的行退出后续计算。整批完成后一起返回。记录从入队到提交的等待时间和从入队到返回的总时间。8 个客户端各自在收到结果后立即发送下一条请求，吞吐取完整成功数除以整轮墙钟。P95 按成功请求取最近秩。下表列出各档第 0 轮，跨轮波动见下一节。

| 模型 | 原始单句 → 优化单句 → 优化合批，句/s | P95，秒 | 每成功句 CPU，ms | 合批 BLEU / chrF |
|---|---|---|---|---|
| PLaMo | 0.871 → 0.881 → 1.502 | 11.07 → 11.30 → 7.03 | 4166 → 4120 → 2345 | 42.40 / 36.02 |
| Hy-MT3 | 0.388 → 0.431 → 0.732 | 23.74 → 22.91 → 14.13 | 9652 → 8561 → 4672 | 49.38 / 41.72 |
| IndexTranslate | 0.323 → 0.371 → 0.652 | 30.68 → 26.05 → 15.69 | 11006 → 10289 → 5736 | 42.03 / 35.68 |

PLaMo 单句候选的 P95 增加约 231 ms。平均每句生成 35.31 个词元时，模板只减少第一次预填充。实际合批 34 次，100 句完整返回，吞吐为原始单句的 1.72 倍。其峰值工作集从 1603 MB 变为 1602 MB。单句和合批在全部 100 句上的生成 ID、长度、终止状态和文本一致。单句 Runner 只保留完整提示长度，合批还保留提示 ID。评分使用 SacreBLEU 2.5.1 的 zh 分词和 chrF 6，签名与逐句差异见 [PLaMo 质量审计](results/batch/plamo.audit.json)。数字检查标记的五例包括 5,000,000 转写为 500 万、1970s 转为 20 世纪 70 年代；第 0097 句把飞机译成“主要部队”的问题在基线中已经存在。

[Hy-MT3](results/batch/hunyuan.csv) 的单句吞吐提升 11.0%，合批吞吐达到原始单句的 1.88 倍。8 客户端下，合批使排队 P95 从 21.93 秒降至 11.03 秒，每批内最慢一行决定返回时刻，服务 P95 从 4.36 秒增至 6.76 秒。峰值工作集从 3764 MB 增至 3793 MB。三档均完成 100 句，[生成 ID、文本和停止状态一致](results/batch/hunyuan.audit.json)。

[IndexTranslate](results/batch/index.csv) 优化后的单句、合批吞吐分别达到原始单句的 1.15 倍、2.02 倍。合批时排队 P95 从 26.73 秒降至 11.29 秒，服务 P95 从 5.52 秒增至 6.67 秒。峰值工作集从 4105 MB 上升到 4462 MB。三档各 100 条全部成功，[生成 ID、文本和停止状态一致](results/batch/index.audit.json)。

以上三项合批倍数以本仓库原始单句为分母，包含提交方式和计算量复用两项变化。首轮的单句和合批在不同时间运行，逻辑 CPU 独占，机器还有其他核上的负载。

## 多轮与并发复测

按 `20261223 + 轮号` 打乱样本。单句 Runner 在偶数轮先跑原版再跑优化版，奇数轮反向。合批驱动在偶数轮依次运行 PLaMo、Hy-MT3、IndexTranslate，奇数轮逆序。合批文件名没有轮号时代表第 0 轮。1 路收到结果后再发下一条，每次只有一行就绪。8 路与 32 路保持各自的闭环并发数，单次提交上限始终为三行。比较前先按稳定句对 ID 对齐输入和输出，三轮按各轮独立统计再取中位数和范围。1、5、10、30 秒内完整成功的句数分别除以该轮总时间，得到相应时限内的吞吐。

下表按 8 路三轮中位数比较单句与合批。吞吐括号内为最小值和最大值，P95 与 CPU 两列依次为原版单句、优化单句、优化合批。倍数取各档吞吐中位数除以原版单句中位数。

| 模型 | 原版单句，句/s | 优化单句，句/s | 单句 / 合批倍数 | P95，秒 | 每成功句 CPU，ms |
|---|---|---|---|---|---|
| [PLaMo](results/batch/plamo.rounds.json) | 0.836（0.691–0.871） | 0.881（0.712–0.889） | 1.05 / 1.47 | 12.02 → 11.42 → 9.11 | 4467 → 4179 → 2893 |
| [Hy-MT3](results/batch/hunyuan.rounds.json) | 0.408（0.388–0.472） | 0.449（0.431–0.508） | 1.10 / 1.79 | 23.41 → 21.49 → 14.79 | 9249 → 8394 → 4712 |
| [IndexTranslate](results/batch/index.rounds.json) | 0.346（0.323–0.384） | 0.371（0.364–0.394） | 1.07 / 1.89 | 27.56 → 26.05 → 15.69 | 11006 → 10289 → 5736 |

三款模型在三档各跑三轮，每轮 100 句，2700 次请求全部成功。各轮原版和两种优化方式的生成 ID、译文、长度和停止状态均匹配。合批报告还保留了完整提示 ID，按句对 ID 重排后三轮相同。表中每个指标取合批三轮中位数，括号内为范围，内存按十进制 MB 计。

| 模型 | 句/s | P95，秒 | CPU ms/成功句 | 平均占用核数 | 峰值工作集，MB |
|---|---|---|---|---|---|
| PLaMo | 1.227（1.072–1.502） | 9.11（7.03–10.05） | 2893 | 3.52 | 1602 |
| Hy-MT3 | 0.732（0.705–0.753） | 14.79（14.13–15.28） | 4712 | 3.55 | 3805 |
| IndexTranslate | 0.652（0.638–0.706） | 15.69（15.61–17.77） | 5736 | 3.68 | 4473 |

PLaMo 的三轮合批吞吐依次为 1.502、1.072 和 1.227 句/s。每批最长生成长度之和为 1609、1584 和 1566，第二轮计算的批次步数更少，每句 CPU 时间却从 2345 ms 增至 3159 ms。不同轮次的批内长度组合和其他 CPU 上的负载均有变化，现有测量无法分离两者的影响。优化单句的三轮 P95 中位数下降了 0.60 秒，P99 中位数却从 12.91 秒增加到 13.99 秒。每轮 P99 只对应 100 条中的第 99 个排序值。

### 闭环并发和时限内吞吐

每个模型的 1 路和 32 路各跑第 0 轮，8 路取三轮中位数。每轮 100 句，P99 对应第 99 个排序值。排队 P95 与服务 P95 分别按每句等待时间、整句时间减等待时间排序，二者不能直接相加。时限从入队开始，超过时限的请求继续计算到自然结束。单个运行时只同时执行一批，1 路的每批只有一行。

| 模型 | 客户端 | 句/s | 整句 P95，秒 | 排队 / 服务 P95，秒 | 5 秒内句/s | 10 秒内句/s | 30 秒内句/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| [PLaMo](results/batch/plamo.capacity.json) | 1 | 0.823 | 2.11 | <0.01 / 2.11 | 0.823 | 0.823 | 0.823 |
| PLaMo | 8 | 1.227 | 9.11 | 6.90 / 3.69 | 0.258 | 1.178 | 1.227 |
| PLaMo | 32 | 1.397 | 26.83 | 24.52 / 3.65 | 0.084 | 0.210 | 1.397 |
| [Hy-MT3](results/batch/hunyuan.capacity.json) | 1 | 0.509 | 3.65 | <0.01 / 3.65 | 0.509 | 0.509 | 0.509 |
| Hy-MT3 | 8 | 0.732 | 14.79 | 10.89 / 6.76 | 0.022 | 0.271 | 0.732 |
| Hy-MT3 | 32 | 0.956 | 37.74 | 34.59 / 4.92 | 0.029 | 0.086 | 0.402 |
| [IndexTranslate](results/batch/index.capacity.json) | 1 | 0.387 | 4.59 | <0.01 / 4.59 | 0.371 | 0.387 | 0.387 |
| IndexTranslate | 8 | 0.652 | 15.69 | 11.29 / 6.67 | 0.020 | 0.189 | 0.652 |
| IndexTranslate | 32 | 0.856 | 41.27 | 37.87 / 5.06 | 0.026 | 0.077 | 0.231 |

Hy-MT3 第 0 轮 8 路与 32 路的 34 个批次成员逐项相同，均生成 2378 个词元。每句 CPU 时间却从 4672 ms 降到 3759 ms，整轮从 136.58 秒降到 104.56 秒。两次运行共享主机的负载不同，无法将这部分收益归因于增加客户端。相同轮次中，PLaMo 从 8 路到 32 路的时间从 66.58 秒增至 71.59 秒，整句 P95 从 7.03 秒增至 26.83 秒。

IndexTranslate 的两档第 0 轮也有相同的 34 个批次，共生成 2540 个词元。8 路时 100 句都在 30 秒内完成，32 路时只剩 27 句。后者每句 CPU 降至 4356 ms，服务 P95 缩短到 5.06 秒，排队 P95 升到 37.87 秒。三个模型在全部 15 轮中的 1500 次请求均成功，每个模型与自身 8 路第 0 轮的完整提示、输出 ID、文本和停止状态一致。

### 长短句同批时的返回延迟

将 8 路的三轮记录按同批原文长度分组。每轮 20 条最短组 q1 语句均进入三行批次。三轮合计有 13 次同批出现最长组 q5，另 47 次同批只有 q1 至 q4。下表列出扣除排队后的服务时间中位数。剩余步数取批内最长生成长度减去当前行生成长度，包含 EOS。每行完成后退出投影计算，完整译文随整批一起交付。

| 模型 | 同批无 q5 / 有 q5，秒 | 剩余步数中位数，无 q5 / 有 q5 | 同一句与 q5 同批时更慢 | 配对服务时间差中位数，秒 |
|---|---:|---:|---:|---:|
| [PLaMo](results/batch/plamo.short.json) | 1.73 / 2.63 | 16 / 39 | 10 / 12 | +1.33 |
| [Hy-MT3](results/batch/hunyuan.short.json) | 2.83 / 4.65 | 9 / 25 | 12 / 12 | +1.74 |
| [IndexTranslate](results/batch/index.short.json) | 3.20 / 5.44 | 9 / 24 | 12 / 12 | +2.22 |

每款有 12 条短句在三轮中都经历了两种组合。对每句分别取有 q5、无 q5 时的服务中位数，再相减。IndexTranslate 第 215 句只生成 9 个词元。第 0 轮与第 126 句同批，后者生成 58 个词元，整批服务 7.00 秒。之后两轮同批最长分别为 15、19 个词元，服务时间为 2.34、2.68 秒。重排同时改变了其他批次和运行时间，配对差值包含跨轮负载波动。

### IndexTranslate 按提示长度选择同批请求

[调度对照](length_policy.py) 使用独立的 [40 句调优集](../reference/data/tune.en-zh.jsonl)，每组八句。Windows CPU 8、10，两个许可，8 个闭环客户端、一个工作线程、最多三行，模型受控预算 8 GiB，操作状态上限 110 MiB。每个进程加载同一个 BF16 模型，独立预热十句。每条请求进入待选队列时调用 `CountIndexTranslateInputTokens`，计时包括计数、调度和推理。队列只考虑已到达的请求，每次优先处理队首。取到结果的客户端继续提交下一条。

FIFO 取队首之后最早到达的两条。近邻方案按完整提示长度与队首之差的绝对值选择两条，同差值保留到达顺序。两档按 FIFO → 近邻、近邻 → FIFO、FIFO → 近邻交替三轮，种子为 20261223 加轮号。同轮提交顺序一致，实际到达间隔由上次完成时间决定。另测等待优先方案，已在至少两批选择中等候的请求排在近邻之前，同样按最早到达优先。该方案后续单独补跑三轮。三档仅用于 `DECODER_LENGTH` 诊断驱动。

[三轮汇总](results/length-policy/summary.json) 采用每轮指标的中位数。整句 P95 取 40 句的第 38 个排序值，短句 P95 取 q1 八句的最大值。排队、服务分别按请求计算。最后一列统计请求出现在可选列表中、当批未被选中的最大次数。

| 选择策略 | 句/s（范围） | 整句 P95，秒 | q1 整句 / 排队 / 服务 P95，秒 | CPU ms/句 | 峰值 MB | 最多等候批次 |
|---|---:|---:|---:|---:|---:|---:|
| FIFO | 0.440（0.433–0.500） | 23.29 | 19.91 / 14.92 / 10.27 | 4402 | 4346 | 2 |
| 近邻 | 0.550（0.450–0.629） | 21.27 | 18.83 / 15.43 / 4.20 | 3511 | 4346 | 3 |
| 等待优先 | 0.599（0.586–0.634） | 17.99 | 19.78 / 13.81 / 4.26 | 3213 | 4346 | 2 |

[九轮原始报告](results/length-policy/) 的 360 次请求均完整成功。各轮逐句的提示和生成 ID、文本、长度与停止状态一致，每轮共生成 1006 个词元。完整提示最长 102 个词元，同批合计最多 249 个。按第 0、1、2 轮排列，FIFO 的批内最长生成长度之和为 483、495、490 步，近邻为 437、465、446 步，等待优先为 441、477、445 步。三档使用与四核正式测试相同的模型 DLL。前两档共用一个调度驱动，加入等待优先后重新构建驱动，报告记录两版摘要。

近邻相对 FIFO 的吞吐中位数增加 24.85%，短句服务 P95 下降 59.12%，短句排队 P95 增加 3.40%。第 1 轮的第 834 句从排队 15.92 秒变为 23.64 秒，整句从 21.31 秒变为 28.53 秒。等待优先将三轮中最差的短句整句时间降到 20.84 秒，但第 2 轮的短句排队 P95 仍达 16.34 秒。补测时同机负载已变化，该档的吞吐差距还包含测试时段的影响。

### 单核同步调用

[每档 5 句的独立诊断](results/single-core/summary.csv) 取调优集从短到长五个长度组的首条，按 670、279、249、413、125 的顺序执行。每次加载后只用一条独立样本预热。固定逻辑 CPU 18，显式设置单许可、一个投影线程、单客户端、单会话和 `DOTNET_PROCESSOR_COUNT=1`。原版和优化版合计 30 次计时请求全部成功，15 对译文的生成 ID、文本、输入长度和停止状态完全相同。表中按原版 → 优化版排列。

| 模型 | 生成词元 | 墙钟，秒 | 句/s | 每成功句 CPU，ms | 峰值工作集，MB |
|---|---:|---|---|---|---|
| PLaMo | 189 | 39.38 → 46.75 | 0.1270 → 0.1070 | 6581 → 8334 | 1583 → 1581 |
| Hy-MT3 | 126 | 79.77 → 79.89 | 0.0627 → 0.0626 | 14519 → 13828 | 3733 → 3732 |
| IndexTranslate | 136 | 137.14 → 144.79 | 0.0365 → 0.0345 | 22838 → 24109 | 4040 → 4029 |

三款单核墙钟均未改善。Hy-MT3 每句 CPU 下降 4.8%，整轮墙钟增加 0.12 秒。各档只测一轮，运行期间其他核仍有推理任务。[EngineOptions](../../../src/Maomi.LLM.Runtime/EngineOptions.cs) 默认给一个计算许可。[PLaMo](../../../src/Maomi.LLM.Runtime.Translation.Plamo/PlamoAdapter.cs)、[Hy-MT3](../../../src/Maomi.LLM.Runtime.Translation.Hunyuan/HunyuanAdapter.cs) 和 [IndexTranslate](../../../src/Maomi.LLM.Runtime.Translation.IndexTranslate/IndexTranslateAdapter.cs) 的便捷入口 `Load` 将许可数设为 `Math.Min(4, Environment.ProcessorCount)`，三个同步会话的默认投影线程上限均为 4。这一组显式绑定了单核，默认进程亲和性仍待复测。

## AMD Linux 复测

Ryzen 7 8745H、Ubuntu 26.04、.NET 11.0.0，固定 CPU 0 至 3，支持 AVX2、FMA 和 AVX-512。沿用 BF16、英译中 dev100、第 0 轮排列、8 个闭环客户端和四个许可。[九份原始记录](../linux/light/) 各完成 100/100 句，[同机逐句核对](../equivalence.csv) 中，各模型的优化单句和合批输出均与原始单句相同。三列依次为原始单句、优化单句、优化合批。每档一轮。

| 模型 | 句/s | P95，秒 | 每成功句 CPU，ms | 峰值工作集，MB |
|---|---|---|---|---|
| PLaMo | 0.822 → 0.848 → 1.570 | 11.74 → 11.41 → 6.63 | 3972 → 3828 → 2242 | 1788 → 1788 → 1785 |
| Hy-MT3 | 0.464 → 0.511 → 0.902 | 20.28 → 18.64 → 11.20 | 7217 → 6488 → 3929 | 3748 → 3770 → 3811 |
| IndexTranslate | 0.403 → 0.438 → 0.766 | 23.75 → 22.12 → 13.36 | 7897 → 7290 → 4581 | 4101 → 4096 → 4466 |

以 Windows 合批第 0 轮为参照，上述九档的生成 ID、文本、长度和停止状态全部一致。两端的合批报告还逐条匹配了 300 组完整提示 ID。[同机上游对照](../reference/README.md#amd-linux-上的上游解码器) 使用 Transformers F32 的八行批次，各模型均完成 100 句，提示和生成 ID 与 C# 合批一致。上游依次为 0.591、0.350、0.290 句/s。权重存储、每批行数和算子实现均有差异。

[独立会话对照](../linux/partition/) 复用同一个已加载模型与四个 CPU 许可。2 × 2 表示两个会话，每个会话最多用两个投影线程。4 × 1 表示四个单线程会话，线程在进程允许的四个 CPU 上调度。两档均逐句执行，每格按 2 × 2 / 4 × 1 排列。六次试验都完成了 100 句，模型卸载后受控预留量均为零。600 条的生成 ID、文本、长度及停止状态与 Windows 第 0 轮合批相同。

| 模型 | 句/s | P95，秒 | 每成功句 CPU，ms | 平均占用核数 | 峰值工作集，MB |
|---|---|---|---|---|---|
| PLaMo | 0.959 / 1.135 | 10.20 / 9.46 | 3544 / 3463 | 3.40 / 3.93 | 1812 / 1842 |
| Hy-MT3 | 0.567 / 0.642 | 17.08 / 17.02 | 5999 / 6099 | 3.40 / 3.92 | 3821 / 3942 |
| IndexTranslate | 0.493 / 0.541 | 19.71 / 20.25 | 7139 / 7246 | 3.52 / 3.92 | 4424 / 4738 |

在单句接口中，三款模型这一轮吞吐最高的配置均为 4 × 1。相较这一档，三行合批吞吐依次为 1.38、1.40、1.42 倍。IndexTranslate 的 4 × 1 比 2 × 2 多用约 314 MB 峰值工作集，整句 P95 增加 0.54 秒。

## 独立留出集

留出验收针对 [FLORES-200 devtest 英译中 1012 句](../reference/data/devtest.en-zh.jsonl)。模型独立加载一次，按与 dev 第 0 轮相同的算法打乱，独立预热 10 句。PLaMo 与 IndexTranslate 依次使用逻辑 CPU 12 至 15，4 个许可。Hy-MT3 使用 18、19，2 个许可。以上进程均在共享负载下运行，每批写一次进度文件，耗时包含这一写入。每条结果保留提示和生成 ID、译文、生成长度、状态与异常详情。评分使用完整语料，超限或其他失败保留原记录，在严格评分中按空译文处理。

逐句 CSV 使用中文分词、启用有效阶数的句级 BLEU 和 chrF，附状态、最后一个词元 ID 和复核标记。主分数按完整语料计算。评分脚本逐项核对清单顺序、输入和输出长度，并校验是否只在最后一位出现该模型的停止 ID。

| BF16 英译中 | 完整成功 | BLEU / chrF | 最长提示 / 最长生成 | 数字标记条数 | 质量验收耗时，秒 |
|---|---|---|---|---|---|
| [PLaMo](results/acceptance/plamo.audit.json) | 1012 / 1012 | 43.28 / 37.24 | 96 / 101 | 18 | 2889.59 |
| [Hy-MT3](results/acceptance/hunyuan.audit.json) | 1012 / 1012 | 44.32 / 37.69 | 99 / 68 | 32 | 7068.05 |
| [IndexTranslate](results/acceptance/index.audit.json) | 1012 / 1012 | 43.78 / 37.54 | 110 / 70 | 28 | 4499.01 |

利用[发布者分词器独立生成的提示摘要](../reference/lengths/devtest/)，把原生完整提示 ID 编码为小端 Int32 后逐条核对 SHA-256，三款各 1012/1012 条相同。原始报告中保留全部输入 ID。

[PLaMo 逐句记录](results/acceptance/plamo.sentences.csv) 中，1012 句均生成停止 ID 16。第 18 句把 1960s 写成“20 世纪 60 年代”，数字形式有变化。第 20 句将国家安全顾问 NSA 误指为国家安全局成员，第 75 句把防止设施降级译为防止升级，第 872 句把旅行警示译为咨询报告。这三条经[原始单句版本复测](results/acceptance/plamo.baseline-replay.json)，提示和生成 ID、文本及停止标记与优化合批逐项相同。

[Hy-MT3 逐句记录](results/acceptance/hunyuan.sentences.csv) 中，1012 句均生成停止 ID 120020。第 75 句把 AUD$45 million 换算成 4500 万澳元，金额一致。第 135 句将 MDT 译为“美国中部时间”，第 251 句把志贺核电站译为“石川核电站”，第 276 句将滑雪成绩 4:41.30 写为“4 分 41 分 30 秒”。[原始单句版本](results/acceptance/hunyuan.baseline-replay.json) 复现了后三处问题。

[IndexTranslate 逐句记录](results/acceptance/index.sentences.csv) 中，1012 句均生成停止 ID 248046。第 153 句把七人制橄榄球写成“7 号橄榄球赛”，第 549 句末尾“随后在贝尔卢斯和乌克兰战线建立”语义不完整，第 565 句把南方古猿译成“澳大利亚猿”，并混写为“萨赫兰thropus”。第 817 句把 ¥ 本地化为“元”，参考答案采用“日元”，原句未指明币种。以上四句的完整提示和生成 ID、文本、停止状态均与[原始单句版本](results/acceptance/index.baseline-replay.json) 相同。

## 中译英交叉检查

[中译英 dev100](../reference/data/dev.zh-en.jsonl) 含五个原文长度组，每组 20 句。使用 10 条独立预热，按第 0 轮顺序提交到 BF16 原生入口，8 个闭环客户端，每次最多三行。逻辑 CPU 18、19，两个许可，开启逐批进度记录。输入提示按发布者分词器的完整 ID 摘要逐句核对。分数为 SacreBLEU 2.5.1 的 13a 分词与 chrF 6。耗时覆盖提交到返回，加载和预热单列在原始报告中。

| 模型 | 完整成功 / 提示匹配 | BLEU / chrF | 最长提示 / 最长生成 | 数字标记 | 诊断耗时，秒 |
|---|---|---|---|---|---:|
| [PLaMo](results/reverse/plamo.audit.json) | 100 / 100 | 28.69 / 57.60 | 111 / 58 | 7 | 240.04 |
| [Hy-MT3](results/reverse/hunyuan.audit.json) | 100 / 100 | 34.46 / 63.17 | 86 / 62 | 7 | 569.85 |
| [IndexTranslate](results/reverse/index.audit.json) | 100 / 100 | 28.08 / 57.74 | 96 / 63 | 7 | 635.75 |

三个模型触发数字检查的都是第 16、28、98、126、189、270、787 句。逐句检查了 21 个译文，金额、人数和日期的数值均相符。例如第 787 句的“5000 万人”译为“50 million people”，第 28 句的“23 亿美元”译为“$2.3 billion”。专名存在偏差。第 28 句 PLaMo 将 Batten 写为 Barten，第 189 句 PLaMo 和 IndexTranslate 把 Morakot 写成 Morak。第 126 句的书名在参考译文中是 Our Dumb World，三款模型分别给出 Our Foolish World、Our Stupid World、Our Stupid World。

用原版模型 DLL 逐句重放第 28、126、189 句，[PLaMo](results/reverse/plamo.baseline-replay.json)、[Hy-MT3](results/reverse/hunyuan.baseline-replay.json)、[IndexTranslate](results/reverse/index.baseline-replay.json) 的九个完整提示、生成 ID、译文及停止标记都与合批一致。第一次使用早期驱动重放 PLaMo 时，驱动固定为英译中，[三条方向错误的记录](results/reverse/plamo.wrong-direction.json) 单独留存。改用支持双向的驱动后，脚本会先核对预热方向。

### 中译英留出集

[完整 devtest 原始记录](results/reverse-acceptance/plamo.zh-en.devtest1012.c8.batch3.json) 使用 Windows 逻辑 CPU 8、10，两个许可，独立预热 10 句。8 路闭环共提交 338 批，1012 句全部自然结束于 ID 16。最长完整提示为 123 个词元，最长生成 65 个词元。语料 BLEU 为 29.42，chrF 为 58.73。整轮 1080.64 秒，含逐批进度写入。[独立脚本核对](../reference/audit/reverse.devtest.plamo.json) 包括打乱后的输入摘要、原文长度、[完整提示 ID 摘要](../reference/lengths/devtest/plamo.zh-en.jsonl)、生成长度和停止条件，1012 句均匹配。

[逐句记录](results/reverse-acceptance/plamo.sentences.csv) 标记 55 条数字差异。另有三条英文输出混入汉字，第 521 句出现“McDer円”，第 736 句将 Sundarbans 写成“Sun徳本爾斯”，第 876 句把水龙卷写成“water竜巻s”。第 131 句把 Fluke 写成 Foulock，第 457 句将军衔和社会等级都译为 rank，第 628 句把河流入海的流量误译成流入河流的水量。

[原版回放](results/reverse-acceptance/plamo.baseline-replay.json) 在 CPU 18 上逐句重放了这六条样本。六个完整提示、生成 ID、译文和停止状态均与上述合批结果相同。

[Hy-MT3 原始记录](../linux/reverse-acceptance/hunyuan.zh-en.devtest1012.c8.batch3.json) 使用 AMD Linux 的四个许可。338 批共 1012 句，全部自然结束于 ID 120020，完整提示最长 99 个词元，最长生成 74 个词元。[独立核对](../reference/audit/reverse.devtest.hunyuan.json) 的 1012 条完整提示 ID 摘要全部相符，BLEU 为 26.36，chrF 为 58.17。

[Hy-MT3 逐句记录](results/reverse-acceptance/hunyuan.sentences.csv) 标记 52 条数字差异和一条英文夹杂汉字。第 68 句把板球术语“三柱门”译为 pillars，第 343 句把“碾成片状”译为 ground into flakes，第 436 句保留了“三分法”三个汉字。另两处需结合语境判断，分别为第 628 句的 sea inflow 和第 808 句的 Hunting and game hunting activities。Windows CPU 8、10 上的[原版单句回放](results/reverse-acceptance/hunyuan.baseline-replay.json) 与 AMD 合批结果的完整提示、生成 ID、译文和停止状态逐项相同。

[IndexTranslate 原始记录](../linux/reverse-acceptance/index.zh-en.devtest1012.c8.batch3.json) 使用 AMD Linux 的四个许可。338 批共 1012 句，全部自然结束于 ID 248046，完整提示最长 107 个词元，最长生成 79 个词元。[逐句核对](results/reverse-acceptance/index.audit.json) 的 1012 条提示 ID 摘要全部一致，BLEU 为 27.61，chrF 为 58.58。

[IndexTranslate 逐句记录](results/reverse-acceptance/index.sentences.csv) 标记 50 条数字差异和两条英文夹杂汉字。第 49 句写成“治理ing”，第 559 句出现“the马拉轨道车”。第 135 句把山区夏令时理解为山区的夏令时间，第 179 句把跳羚队译为 cheetah team，第 234 句将 Lakkha Singh 写成 Rak Singh。Windows CPU 12 至 15 上的[原版单句回放](results/reverse-acceptance/index.baseline-replay.json) 使用两个许可，复核这五条及下述三条带尾空格的输入，八条完整提示、生成 ID、文本及停止状态均与 AMD 合批结果相同。

第 74、137、750 句的末尾各有一个 ASCII 空格。原文直接编码得到 40、20、31 个词元。[IndexTranslate 的模板](../../../src/Maomi.LLM.Runtime.Translation.IndexTranslate/IndexTranslatePrompt.cs) 会先裁剪首尾空白，接口 `SourceTokenCount` 返回裁剪后的 39、19、30。套模板后对应 70、50、61 个词元，[独立分词审计](../reference/audit/reverse.devtest.index.json) 也逐项匹配发布者的完整提示。

### 十个方向的完整提示核对

[分词检查](prompt_ids.py) 在 Windows CPU 8 上分别加载原版和优化版的六个模型程序集，使用[测试入口](PromptIds.cs) 读取各自生产分词器的完整结果。每个程序集处理十个方向的 dev 各 100 句，另加英中双向 devtest 各 1012 句，共 3024 条。对每条记录比较原文词元数、带模板的完整长度，以及按小端 Int32 顺序拼接全部提示 ID 后计算的 SHA-256。IndexTranslate 的原文计数取裁剪首尾空白之前的词元序列。

六组共 18,144 条分词结果与[发布者分词器输出](../reference/lengths/) 全部一致。[分方向统计](results/prompt-ids.json) 保存了输入清单、发布者摘要文件和实测程序集的 SHA-256。此项只运行分词和模板拼接，生成结果另由逐句抽检核对。

### 同一会话交替语言

[多语抽检](multilingual.py) 使用另外八个方向的 dev 语料。每个方向取五个长度组中的首句，按英日、日英、中法、法中、英法、法英、中日、日中的顺序交替五轮。每款每版在同一同步会话中顺序执行 40 次，前置一条英日预热。每个进程固定一个逻辑 CPU 和一个计算许可。按稳定 ID 逐句核对生成 ID、文本、长度、状态及是否达到上限。单句接口记录的原文和完整提示长度分别与发布者分词结果核对。每个方向仅抽五句，检查切换语言时的结果一致性。

| 模型 | CPU | 优化版完整成功 | 与原版一致 | 原文 / 提示长度匹配 | 生成词元合计 |
|---|---:|---:|---:|---:|---:|
| [PLaMo](results/multilingual/plamo.csv) | 18 | 40 | 40 | 40 / 40 | 1241 |
| [Hy-MT3](results/multilingual/hunyuan.csv) | 19 | 40 | 40 | 40 / 40 | 1358 |
| [IndexTranslate](results/multilingual/index.csv) | 17 | 40 | 40 | 40 / 40 | 1208 |

法译中第 473 句讲西班牙王位继承战争。原文中的 « la Première Guerre » 在该句指首场以权力平衡为核心问题的战争，PLaMo 和 IndexTranslate 都写成了“第一次世界大战”。日译中第 852 句把传统烹饪方法 hangi 写成“铁锅”的是 IndexTranslate。两版在这些例子上有相同的译文。

每款各跑一轮，先优化版后原版，执行期间同机还有其他基准。按原版 → 优化版列出 40 句的墙钟时间，PLaMo 为 510.49 → 532.49 秒，Hy-MT3 为 1063.02 → 1313.72 秒，IndexTranslate 为 1144.70 → 1658.41 秒。三款的多语单核耗时都增加。IndexTranslate 的进程 CPU 时间为 795.00 → 1093.30 秒，两档分别占单核墙钟的 69.5% 和 65.9%。这组没有交替复测，无法区分机器负载和模型改动各自的影响。

## 预填充与后续生成

独立诊断构建把计时器插入临时源代码副本。CPU 16、17，2 个许可。先执行一次预热，再跑调优集的 `flores200.dev.0251.en-zh` 和 `flores200.dev.0494.en-zh`。每次只运行三步，第三步完成 logits 和候选选择后强制结束。前两步自然生成的前缀逐个 ID 相等，含预热的 27 对完整 F32 logits 向量 SHA-256 全部相等。这里的强制结束样本仅用于数值和耗时诊断。

| 模型 | 完整提示长度 | 预填充合计，ms | 后续四步合计，ms | 候选预填充 gate/up、down、其他投影，ms | 候选后续四步词表投影，ms |
|---|---|---|---|---|---|
| PLaMo | 34、80 | 2577 → 2678 | 821 → 777 | 1231、645、546 | 134 |
| Hy-MT3 | 38、90 | 9151 → 4964 | 2692 → 1504 | 2312、1180、1050 | 165 |
| IndexTranslate | 44、102 | 6308 → 5287 | 1450 → 1364 | 1857、918、1743 | 341 |

[stages.csv](results/stages.csv) 汇总非预热行。forward 包括模型内部投影、归一化和注意力，encode 与 select 在其外。原始 CSV 逐步记录调用次数、墙钟和调用线程分配量。CPU 时间按进程整轮测量。共享负载会影响这次短诊断，尤其是 PLaMo 预填充和 Hy-MT3 后续步。三个模型预填充的 gate/up 与 down 均占主要时间。IndexTranslate 的 18 层线性注意力在这两条提示中用时约 361 ms，另有六层全注意力约 38 ms。输出投影占其后续步约四分之一。

### 固定前缀与上游逐步核对

[固定回放](fixed_prefix.py) 使用上述相同三条输入。原始单句的前两个自然生成 ID 作为固定续写，两端分别完成预填充、读入第一个 ID、读入第二个 ID 三步。每步在强制选择前采集全词表原始 logits、处理后的候选分数和自然首选 ID。Hy-MT3 对已出现的 ID 使用一次 1.05 重复惩罚。第三步只比较强制结束前的计算结果。上游分词器独立套模板，逐步检查完整输入、强制前缀和实际缓存长度。

原生固定回放的 27 个完整 logits 向量与原生基线逐位一致。与上游对照时，三款模型均在预填充末尾的首步出现浮点差异，27 步的自然首选 ID 及有序前五名均一致。下表按每款 9 步取绝对误差最大值。原始 logits 和处理后的分数有相同的最大绝对误差。缓存核对覆盖全部有效位置、头和层，上游的 K、V 先从头优先调整到位置优先。PLaMo 比较旋转前的 K，另外两款比较旋转后的 K。

| 模型 | 词表维数 | logits 和候选分数 | K | V | 卷积状态 | 递归状态 |
|---|---:|---:|---:|---:|---:|---:|
| [PLaMo](results/fixed-prefix/plamo.json) | 107520 | 2.193e-5 | 7.063e-6 | 5.150e-5 | — | — |
| [Hy-MT3](results/fixed-prefix/hunyuan.json) | 120818 | 1.979e-5 | 4.276e-5 | 3.252e-6 | — | — |
| [IndexTranslate](results/fixed-prefix/index.json) | 248320 | 2.098e-5 | 1.194e-5 | 2.360e-5 | 1.431e-5 | 6.676e-6 |

两侧分别运行在逻辑 CPU 18、19，各两线程。权重同源，原生直接映射 BF16，上游将权重转为 torch.float32，使用 PyTorch 2.15.0+cpu。PLaMo 使用发布者代码及 Transformers 4.57.1，Hy-MT3、IndexTranslate 使用 5.6.0。Hy-MT3 加载时提示 dynamic RoPE 有五个未识别字段，IndexTranslate 的线性注意力回退到 PyTorch 实现。结果适用于此次提示范围。每步保留两端前五名、全向量摘要、误差最大位置与数值、逐层缓存差异及计时。完整 F32 临时文件保存在 `G:/mt-lab/decoder/fixed-v3`，可用下方命令重建。

下表仅统计两条非预热调优句的模型前向耗时，单位为毫秒。原生在 Forward 内计时，上游使用模型入口与返回钩子。两端都在模型前向计时区间外导出缓存和比较向量。原生第二、三次请求复用固定模板，保留完整的注意力历史。诊断有额外插桩和共享负载，样本各一轮。

| 模型 | 两次预填充，原生 / 上游 | 后续四步，原生 / 上游 |
|---|---:|---:|
| PLaMo | 2541 / 4218 | 992 / 1726 |
| Hy-MT3 | 5031 / 10884 | 1658 / 3055 |
| IndexTranslate | 7004 / 15017 | 2455 / 4692 |

### 模板复用和实测边界

每个已加载模型最多保存两个独立编码的固定指令前缀，各自最多 32 个词元。每次仍完整分词，逐个 ID 检查模板边界并要求剩余输入非空。只有 AVX2/FMA 普通请求启用复用。首个写入者沿用正常预填充，完成后发布只读快照。填充中的同类请求、未命中且已满的模板或边界变化均走完整计算。失败后可重试，最后租约释放时清空模型快照。用户正文和生成结果只归各请求所有。

| 模型 | 英译中模板词元 | 保存内容 | 两槽新增受控预算 | 模型常量预算 |
|---|---:|---|---:|---:|
| PLaMo | 12 | 16 层未旋转 K 和 V | 2 MiB | 258 MiB |
| Hy-MT3 | 23 | 32 层旋转并归一化的 K 和 V | 9 MiB | 201 MiB |
| IndexTranslate | 22 | 6 层 KV、18 层卷积前 QKV/A/B | 29 MiB | 541 MiB |

完整注意力的单槽原始字节数为 `词元数 × 2 × 层数 × KV 宽度 × 4`，KV 宽度依次为 128、512、512。IndexTranslate 每槽还需 `词元数 × 18 × (6144 + 16 + 16) × 4` 字节。命中后把这些投影与新输入接起来，在该请求自己的卷积和递归工作区内重放，保持每 64 行的归约边界。模型的计数扩展方法分别为 `CountPlamoInputTokens`、`CountHunyuanInputTokens`、`CountIndexTranslateInputTokens`，包含完整模板和语言标记。

### Q8_0 下投影

[投影微基准](ProjectionProbe.cs) 固定单个逻辑 CPU 16，禁用分层编译。每个形状单独预热一次、测五次，整个进程按 ABBA、BAAB 两组顺序切换基线与实验 DLL。比较每组各十次的耗时中位数。45 个形状的结果均逐位一致。[原始 CSV](results/probe/) 保存试验版全部宽度。下表列出基线耗时除以实验耗时。

| 宽度 | 第一组 2 行 / 3 行 | 第二组 2 行 / 3 行 | 选择 |
|---|---|---|---|
| 1536 | 1.081 / 1.040 | 0.958 / 0.991 | 保留原路径 |
| 2048 | 0.835 / 0.643 | 1.298 / 1.405 | 保留原路径 |
| 6144 | 1.192 / 1.071 | 1.709 / 1.424 | 采用寄存器复用 |

6144 宽度的两至三行投影直接展开两个输出列的量化块，保留八条 F32 累加链和归约顺序，省去每四列 96 KiB 面板的写入和重读。奇数列、单行、其他宽度以及缺少 AVX2/FMA 的环境继续走已有实现。混合量化的 Q6_K 下投影由原有内核处理。

[.NET 11 JIT 反汇编](results/probe/q8-jit.asm) 的两行和三行特化分别为 1164、1522 字节。内层将两个 8 字节块用 `vpmovsxbd` 有符号扩展，`vcvtdq2ps` 转浮点，乘各自的缩放因子后执行四条或六条向量 FMA。复测时设置 `DOTNET_TieredCompilation=0` 和 `DOTNET_JitDisasm=Maomi.LLM.Runtime.Models.Translation.TranslationQ8:Multiply*` 后运行 Hunyuan 测试宿主的 `--quant`。

## 两线程短句与流式回归

[12 档候选记录](results/optimized/) 使用 10:59:52 构建的三个模型 DLL，每个模型覆盖四种布局。该构建仅在 6144 宽度启用 Q8_0 新路径。1536 和 2048 的试验版只用于前述微基准，两个宽度的优化均已撤回。13:39 从最终源码重新生成 Release，[构建摘要](results/identities.csv) 中 `candidate`、`acceptance`、`queue-rounds` 和 `verify-final` 的三个模型 DLL 与 Runtime DLL 的 SHA-256 分别一致。驱动后来增加了排队和文档测试入口，重建的 Decoder.dll 与 `queue-rounds` 一致。

为让同一个驱动直接引用基线源码，Decoder.csproj 后续增加了 `SourceRootDir` 参数。[两次独立目录重建](results/rebuild.csv) 各自通过 Release 编译，均为零警告、零错误。更换中间目录后 DLL 整文件摘要发生变化。用 PEReader 按方法定义顺序拼接所有具备方法体的 IL 字节，再追加托管资源区计算 SHA-256，原版及优化版各 5 个程序集都和对应归档相同。两个驱动都按支持双向的 `verify-final` 版本比对。

加入长度调度实验后再次编译普通驱动和文档驱动，两次均为零警告、零错误。重建清单中，`verify-policy` 的五个程序集均与 `verify-final` 的 IL 和资源相同。`verify-cases` 的四个库与早期文档实验相同，文档驱动自身的摘要有变化。按声明类型、方法名和方法体长度核对，差异集中在随驱动一同编译的 QueuedBatch 类型。文档实验经 `DECODER_CASES` 直接调用 DocumentCases。

CPU 18、19，2 个许可，模型独立加载。一次预热后执行三轮，轮换两条独立请求与一个三条批次的提交顺序。每轮五个固定句子，每档十五个结果。此表的句/s 取每轮成功数除以三次提交到返回耗时之和，再取三轮中位数，排除日志序列化和两次提交之间的间隔。P95 以 15 行计算，等于样本最大值。批内三行共用最终返回时刻。首词元一列按每批最迟拿到第一个有效 ID 的时间取九次提交的中位数。事件中的 ID 在成功完成前都是临时值，首个可显示译文在最终返回时可用。

| 模型 / 布局 | 句/s，基线 → 候选 | 整句 P95，ms | CPU ms/句 | 首词元，ms |
|---|---|---|---|---|
| PLaMo BF16 | 0.762 → 0.711 | 3449 → 3885 | 2169 → 1795 | 760 → 539 |
| PLaMo Q8_0 | 0.969 → 1.229 | 2883 → 2005 | 1726 → 1432 | 471 → 332 |
| PLaMo Q4_K | 0.441 → 1.076 | 6207 → 2688 | 1871 → 1645 | 1139 → 329 |
| PLaMo Q4_K_M | 0.803 → 0.821 | 2819 → 3128 | 1946 → 1926 | 609 → 417 |
| Hy-MT3 BF16 | 0.327 → 0.479 | 7105 → 5777 | 4489 → 2901 | 2268 → 798 |
| Hy-MT3 Q8_0 | 0.363 → 0.551 | 7566 → 4914 | 3838 → 2729 | 2131 → 704 |
| Hy-MT3 Q4_K | 0.273 → 0.544 | 14344 → 6325 | 4052 → 2938 | 2059 → 754 |
| Hy-MT3 Q4_K_M | 0.352 → 0.534 | 6837 → 4584 | 4112 → 2932 | 1731 → 701 |
| IndexTranslate BF16 | 0.335 → 0.335 | 7640 → 9759 | 4988 → 4696 | 1914 → 1573 |
| IndexTranslate Q8_0 | 0.249 → 0.412 | 9150 → 6975 | 5024 → 3546 | 2884 → 1438 |
| IndexTranslate Q4_K | 0.339 → 0.380 | 6519 → 6941 | 4592 → 3727 | 2081 → 1035 |
| IndexTranslate Q4_K_M | 0.287 → 0.318 | 9175 → 8387 | 4933 → 4582 | 2491 → 1504 |

[summary.csv](results/summary.csv) 列出每档最小和最大吞吐、加载、首次调用、受控预算、分配量及峰值工作集。共享负载下，PLaMo BF16 吞吐下降 6.7%，IndexTranslate BF16 基本持平，另有若干 P95 回退。PLaMo Q4_K 的墙钟差距远大于 CPU 时间差距。每档基线与候选的 180 对非预热结果均逐项核对了源文本、输入和生成 ID、文本、停止标记及缓存长度。驱动还核对事件 ID 与最终生成 ID、CPU 许可上限及关闭后的资源计数。跨量化布局的输出可能不同。

把每档重复的输入合并后，单独比较每款模型的三种 GGUF 与自身 BF16，45 对中有 41 对的生成 ID 和文本完全一致。[四条差异](results/layout-differences.csv) 保留从零计数的首个分歧位置、两侧词元 ID 和生成长度。Hy-MT3 Q4_K_M 和 IndexTranslate 两种 Q4 对 “The door is closed.” 的措辞各有变化。IndexTranslate Q4_K_M 还将“请勿在端口 8080 上重启服务器”改为“请勿在 8080 端口重启服务器”。这五句只覆盖固定的短句回归范围，完整留出集评分使用 BF16。

### 内存预算核对

下表按 MiB 计。每格依次为模型和运行时已创建、会话尚未创建时的受控预留量，以及短句进程峰值工作集。两项分别从 `reserved` 和 `peakBytes` 换算。原始 BF16 与三个 GGUF 布局各自采用独立进程，映射页实际驻留量受访问模式和操作系统影响。

| 模型 | BF16 | Q8_0 | Q4_K | Q4_K_M |
|---|---|---|---|---|
| PLaMo | 1958.7 / 1517.5 | 1167.1 / 873.8 | 742.6 / 528.0 | 874.8 / 620.0 |
| Hy-MT3 | 3620.7 / 3583.9 | 2027.9 / 1989.5 | 1173.9 / 1136.6 | 1342.0 / 1304.7 |
| IndexTranslate | 4883.4 / 4028.1 | 2470.8 / 2314.9 | 1573.8 / 1412.9 | 1830.3 / 1668.4 |

四个布局相对各自原始版本增加的受控预留量均与两个模板槽的额度相符。三行提交时，PLaMo 和 Hy-MT3 使用 33 MiB 操作状态预算。IndexTranslate 还为两行独立的线性状态分别增加 20 MiB，合计 105 MiB。完整提示 512、生成上限 160 时，每行最多向前计算 671 个位置。按三行、K 和 V 各一份、每元素 4 字节计算，三款模型的 KV 数据分别最多约 31.45、251.63、47.18 MiB，另计缓存块取整、元数据、输入、暂存区和其他运行时资源。驱动的单次操作状态上限为 110 MiB，模型加载器受控预算为 8 GiB。

## 上游对照与测试

[双向原始记录](results/business-data/) 使用与 [上游 Transformers](../reference/upstream/) 相同的三个原始权重文件。每款模型在英译中和中译英各比较 business.12 和 business.15 两句及一条独立预热，三款合计 12 条业务句和 6 条预热句。完整提示 ID、含 EOS 的生成 ID 和最终文本均一致。两端均自然结束。上游使用 torch.float32、CPU 12 至 15，原生诊断使用 BF16 映射、CPU 16 至 17。线程及精度条件不同，只做正确性核对。

[另一次同步单句对照](results/upstream/business.csv) 将两端都固定在逻辑 CPU 12 至 15，使用四个线程。每个方向按种子 20261223 打乱业务集，独立预热一条后顺序翻译上述两句。C# 使用 .NET 11 Runner 的单客户端、单会话入口，直接映射 BF16 权重，按 F32 计算。Transformers 用 PyTorch 2.15.0+cpu 将同一份权重转为 F32。两端的贪心解码配置对齐，12 条业务句的提示长度、生成 ID、生成长度、停止状态和译文逐条一致。

各列依次列出 C# / Transformers 两句合计，峰值工作集按进程历史最高值计算。C# 按方向单独加载，上游复用已加载的同一模型。墙钟和 CPU 时间均排除读文件、加载和预热，C# 从分发请求计至完成，上游的循环还包含逐条打印。每个方向只跑一轮，两句的耗时仅用于诊断。主表的吞吐来自另一组 CPU 上的 dev100 闭环负载。

| 模型 | 方向 | 生成词元 | 墙钟，秒 | CPU，秒 | 峰值工作集，MB |
|---|---|---:|---:|---:|---:|
| PLaMo | 英译中 | 38 | 3.56 / 11.69 | 12.61 / 25.84 | 1581 / 5830 |
| PLaMo | 中译英 | 29 | 2.88 / 7.55 | 9.69 / 21.86 | 1580 / 5830 |
| Hy-MT3 | 英译中 | 28 | 7.18 / 28.82 | 21.86 / 60.53 | 3723 / 11116 |
| Hy-MT3 | 中译英 | 31 | 7.58 / 37.25 | 24.14 / 56.41 | 3721 / 11116 |
| IndexTranslate | 英译中 | 31 | 7.77 / 19.62 | 27.28 / 52.84 | 4004 / 13765 |
| IndexTranslate | 中译英 | 36 | 10.51 / 20.77 | 29.05 / 55.42 | 4004 / 13765 |

[测试日志](results/checks.txt) 覆盖三个包的 .NET 8 至 11 构建、工作区布局、真实 BF16 批次重排与结束行压缩、流式、取消回滚及重试。另测 IndexTranslate 线性状态与跨块分头，Hy-MT3 测试宿主覆盖模板边界、竞争、容量以及 BF16 和量化投影的标量、无 FMA、非对齐和尾列路径。Windows 自动换行曾让 SHA 校验的内嵌 JSON 失配，[首次失败](results/baseline.err) 已留档。所有基线保留仓库原始 LF 字节，新增 .gitattributes 规则固定后续检出格式。

[独立 NuGet 消费者](results/consumer.txt) 从本地包源还原这三个模型及 Runtime，在 .NET 8.0.30、9.0.19、10.0.11、11.0.0 上分别载入三个原始权重，运行共 12 组计数、超限拒绝和卸载检查。.NET 11 另外执行一次单步推理，核对实际提示长度。用空格分隔的 test 重复 491、488、481 次，分别使 PLaMo、Hy-MT3、IndexTranslate 的完整提示达到 512 词元，各加一次均被拒绝。[关闭硬件指令的合成测试](results/scalar.txt) 还覆盖标量量化投影与模板边界。

项目自带的 [pack-runtime-modules.ps1](../../../tools/pack-runtime-modules.ps1) 还按实际依赖闭包重新打包了三款模型及 Runtime。本地版本为 `0.1.5-decoder-local`。脚本逐项校验了四个目标框架的程序集、符号和依赖，生成[包及符号摘要](results/package-manifest.json)。从这次的本地源重新还原到独立缓存，四个包的 SHA-256 与清单一致，[第二次消费测试](results/package-restore.txt) 在 CPU 16、17 上再次通过全部 12 组检查。

## 业务、字幕与文档

[原始结果](results/documents/) 使用两个计算许可，与其他负载共享机器。长文选取 `extracts.0.en-zh` 的 4472 个字符、8 段共 32 个已标注句子。先由段、句 ID 重建并比对原文，再逐句调用模型计数 API 核验模板预算，每次提交最多三句，各句单独翻译，按段落重新组合。计时覆盖校验、计数、翻译、拼接，输入文件读取和模型预热单列。保留字幕时间与 ID，未传入前后文。业务组和长文组分别计算句级语料 BLEU、chrF。异常和边界记录使用计数 API 检查，仅记录拒绝或实际长度。

三个模型分别完成 20 条英译中业务、20 条中译英业务和 32 句英译中文档。各列的分数依次为 BLEU / chrF。文档计时包含其他任务共享内存带宽造成的波动。PLaMo、Hy-MT3 使用逻辑 CPU 18、19，IndexTranslate 使用 12 至 15，均为 2 个许可。

| 模型 | 英译中业务 | 中译英业务 | 英译中文档 | 文档耗时，秒 | 文档最长完整提示 |
|---|---|---|---|---|---|
| [PLaMo](results/documents/plamo.audit.json) | 55.73 / 61.22 | 49.09 / 67.37 | 38.40 / 34.85 | 427.50 | 77 |
| [Hy-MT3](results/documents/hunyuan.audit.json) | 52.60 / 59.39 | 50.70 / 68.36 | 45.06 / 38.42 | 378.45 | 78 |
| [IndexTranslate](results/documents/index.audit.json) | 52.29 / 59.18 | 47.80 / 66.30 | 38.97 / 34.12 | 277.21 | 87 |

三个模型均将 2025-08-17 本地化。PLaMo 将 `git status` 改成“git 状态”，配置示例出现“设置为并等待”，最后一条咖啡字幕“请把那个改成两个”缺少场景信息。[原始版本复测](results/documents/plamo.en-zh.base.jsonl) 的三处问题与本次生成 ID 和译文一致。Hy-MT3 和 IndexTranslate 将 ms 转成毫秒，Hy-MT3 将 19:40 改成 19 点 40 分。IndexTranslate 丢失了第 15 条输入里的换行，上游实现复现了这一现象。两个文档进程曾重复运行 Hy-MT3 中译英业务组，[另一份记录](results/documents/hunyuan.zh-en.repeat.json) 的 20 条输出及 ID 全部一致。驱动现在在执行前占用该结果路径。

PLaMo 和 IndexTranslate 的计数入口拒绝空串与纯空白，Hy-MT3 英译中对这两条得到 24、26 个提示词元。参考分词器长度 508、510、511 的三组输入在各模型添加模板后均被拒绝。每个模型还分别验证了完整提示超限和 UTF-8 字节超限。

## 复算

从仓库根目录执行。正式基线和候选 Runner 使用总基准目录的构建。独立诊断的基线使用相同的驱动和基线版本的模型项目。为避免自动换行修改已校验配置，可用 `git -c core.autocrlf=false archive` 提取基线。下列输出目录需为新的实验目录。

```powershell
$decoder = 'benchmarks/Translation.Cpu/decoder'
$models = 'G:/models/maomi-bench'
$lab = 'G:/mt-lab/decoder'
$assets = 'F:/workspace/maomi_llm/artifacts'
$original = 'G:/maomi-translation-base/src'
dotnet build benchmarks/Translation.Cpu/Runner -c Release --artifacts-path G:/mt-lab/base -p:SourceRootDir=$original -p:NuGetAudit=false
dotnet build benchmarks/Translation.Cpu/Runner -c Release --artifacts-path G:/mt-lab/candidate -p:NuGetAudit=false
dotnet build benchmarks/Translation.Cpu/Runner -c Release --artifacts-path G:/mt-lab/pair -p:PackedM2M=true -p:PackedMarian=true -p:NuGetAudit=false
foreach ($name in 'plamo','hunyuan','index') {
    & G:/mt-lab/ref/venv/Scripts/python.exe -B -X utf8 benchmarks/Translation.Cpu/reference/hf_cpu.py $name --pairs en-zh zh-en --cpus 12,13,14,15 --threads 4 --limit 2
}
G:/mt-lab/ref/venv/Scripts/python.exe -B -X utf8 "$decoder/upstream_business.py"
G:/mt-lab/ref/venv/Scripts/python.exe -B -X utf8 "$decoder/single_core.py"
dotnet build "$decoder/Decoder.csproj" -c Release --artifacts-path "$lab/old-build" -o "$lab/base" -p:SourceRootDir=$original -p:NuGetAudit=false
dotnet build "$decoder/Decoder.csproj" -c Release --artifacts-path "$lab/build" -o "$lab/queue"
dotnet build "$decoder/Decoder.csproj" -c Release --artifacts-path "$lab/case-build" -o "$lab/cases" -p:DefineConstants=DECODER_CASES
dotnet build "$decoder/Decoder.csproj" -c Release --artifacts-path "$lab/length-build" -o "$lab/length" -p:DefineConstants=DECODER_LENGTH
New-Item -ItemType Directory -Path "$lab/length-measured"
Copy-Item "$lab/length/Decoder.*" -Destination "$lab/length-measured"
Copy-Item "$lab/queue/Maomi.LLM.*.dll" -Destination "$lab/length-measured"
G:/mt-lab/ref/venv/Scripts/python.exe -B -X utf8 "$decoder/length_policy.py" --driver "$lab/length-measured/Decoder.dll"
python benchmarks/Translation.Cpu/run.py --versions base candidate --models plamo hunyuan index --rounds 3 --clients 8 --workers 1 --output matrix
python "$decoder/batch.py" --driver "$lab/queue/Decoder.dll"
python "$decoder/batch.py" --driver "$lab/queue/Decoder.dll" --clients 8 --start 1 --rounds 2
python "$decoder/batch.py" --driver "$lab/queue/Decoder.dll" --clients 1 32
G:/mt-lab/ref/venv/Scripts/python.exe -X utf8 "$decoder/batch.py" --driver "$lab/queue/Decoder.dll" --acceptance-mask 61440 --models plamo index
G:/mt-lab/ref/venv/Scripts/python.exe -X utf8 "$decoder/batch.py" --driver "$lab/queue/Decoder.dll" --acceptance-mask 786432 --models hunyuan
python "$decoder/replay.py" plamo 20 75 872 --driver "$lab/base/Decoder.dll"
python "$decoder/replay.py" hunyuan 135 251 276 --driver "$lab/base/Decoder.dll" --mask 786432
python "$decoder/replay.py" index 153 549 565 817 --driver "$lab/base/Decoder.dll" --mask 786432
G:/mt-lab/ref/venv/Scripts/python.exe -B -X utf8 "$decoder/batch.py" --driver "$lab/queue/Decoder.dll" --reverse-mask 786432
G:/mt-lab/ref/venv/Scripts/python.exe -B -X utf8 "$decoder/batch.py" --driver "$lab/queue/Decoder.dll" --models plamo --reverse-acceptance-mask 1280
python -B -X utf8 "$decoder/replay.py" plamo 131 457 521 628 736 876 --driver "$lab/base/Decoder.dll" --mask 262144 --reverse-acceptance
python -B -X utf8 "$decoder/replay.py" hunyuan 68 343 436 628 808 --driver "$lab/base/Decoder.dll" --mask 1280 --reverse-acceptance
python -B -X utf8 "$decoder/replay.py" index 49 74 135 137 179 234 559 750 --driver "$lab/base/Decoder.dll" --mask 61440 --reverse-acceptance
foreach ($name in 'plamo','hunyuan','index') {
    python -B -X utf8 "$decoder/replay.py" $name 28 126 189 --driver "$lab/base/Decoder.dll" --mask 524288 --reverse
    & G:/mt-lab/ref/venv/Scripts/python.exe -B -X utf8 "$decoder/multilingual.py" $name
}
python "$decoder/documents.py" --driver "$lab/cases/Decoder.dll"
& "$decoder/package.ps1" -Output "$lab/new-consumer" -Models $models
$feed = Join-Path $PWD 'artifacts/runtime-packages/decoder-recheck'
& ./tools/pack-runtime-modules.ps1 -OutputPath $feed -Version 0.1.5-decoder-local -ModuleIds Maomi.LLM.Runtime.Translation.Plamo,Maomi.LLM.Runtime.Translation.Hunyuan,Maomi.LLM.Runtime.Translation.IndexTranslate
& "$decoder/package.ps1" -Output "$lab/official-consumer" -Models $models -PackageSource $feed -Mask 196608
& "$decoder/run.ps1" -Driver "$lab/queue/Decoder.dll" -Models $models -Gguf "$assets/mt-mixed-1214" -HunyuanGguf "$assets/hy-gguf-1214" -Output "$lab/new-short" -Formats bf16,q8_0,q4_k_m,q4_k
& "$decoder/business.ps1" -Driver "$lab/queue/Decoder.dll" -Models $models -Output "$lab/new-business"
python "$decoder/profile.py" "$lab/new-profile-base" --revision 7217dedb --models $models
python "$decoder/profile.py" "$lab/new-profile-candidate" --models $models
python "$decoder/profile.py" "$lab/new-fixed" --models $models --mask 786432 --fixed
foreach ($name in 'plamo','hunyuan','index') {
    & G:/mt-lab/ref/venv/Scripts/python.exe -B -X utf8 benchmarks/Translation.Cpu/reference/lengths.py $name --acceptance
    & G:/mt-lab/ref/venv/Scripts/python.exe -B -X utf8 benchmarks/Translation.Cpu/reference/lengths.py $name --acceptance --direction zh-en
    & G:/mt-lab/ref/venv/Scripts/python.exe -B -X utf8 "$decoder/fixed_prefix.py" $name "$lab/new-fixed"
}
G:/mt-lab/ref/venv/Scripts/python.exe -B -X utf8 "$decoder/prompt_ids.py" --base "$lab/base" --candidate "$lab/queue"
python "$decoder/summarize.py"
G:/mt-lab/ref/venv/Scripts/python.exe -X utf8 "$decoder/audit.py"
```

`summarize.py` 读取归档的 results 子目录，并重建 summary.csv、layout-differences.csv 和 stages.csv。微基准由 `dotnet run -c Release --project tests/Maomi.LLM.Hunyuan.Tests -- --projection-benchmark` 启动。设置 `TRANSLATION_CPU_MASK=65536` 和 `DOTNET_TieredCompilation=0`。最终构建只保留 6144 宽度的新路径。
