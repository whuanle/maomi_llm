# 第四轮翻译 CPU 优化

基线使用[第三轮](../round3/README.md)最终构建 r3final。Marian F32 四核八路目标为提升 20% 并降低 P95，继续挑战同源 CT2 的 1.2 倍。检查一、四、八会话的调度代价和异长输入回退，要求生成 ID、译文、停止原因以及精确投影结果一致。正式计时固定四个性能核，使用独立调优集、dev100 和 devtest。

## 复测条件

2026 年 12 月 26 日，Windows 11 x64，Intel Core i5-13600KF。逻辑 CPU 0、2、4、6，掩码 85，四个性能核。工作树 `G:/maomi-translation`，分支 `codex/translation-cpu-20261223`，含 `f081789` 后第三轮本地改动。使用 [同源权重](../encoder/weights.json)和[转换回执](../reference/conversion/)，.NET 11 Release JIT，关闭分层编译。每进程先用独立的 10 句预热。主表为 FLORES-200 dev 英译中 100 句，随机种子 20261223 加轮号，同轮同序，三方轮换，包含排队、分词、编码、贪心生成、反分词和交付。上限 160 个词元，418M 强制首个语言标记。P99 每轮只有 100 个样本。

C# [驱动](../Runner/Program.cs)在同一模型上建八个独立 `BatchedAdapter` 会话，每会话设置 `MaxProjectionThreads = 1`，加载器 `MaxCpuConcurrency = 4`，响应完成即补入下一句。CT2 4.9.3 使用[前轮选定的配置](../reference/converted-batched/selection.json)，一个实例，四线程，八行 F32，收齐一批或到达尾批后一起返回。两种服务方式会影响 P95。Web 的 SMALL-100 仍使用四会话 `PackedAdapter`。本轮为本机 C# 复测，其他模型、量化布局、HTTP 和 AMD Linux 的历史记录见[总报告](../RESULTS.md)。

## 八会话同源对照

| 模型与版本 | 句/秒 | 三轮范围 | P50 / P95 / P99 毫秒 | CPU 毫秒/句 | 平均核数 | 进程峰值 MiB | 源字符/秒 | 生成词元/秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Marian F32 第三轮 | 20.098 | 19.564–20.171 | 352 / 671 / 744 | 191 | 3.84 | 403 | 2497 | 485 |
| Marian F32 第四轮 | 28.730 | 28.259–28.730 | 246 / 461 / 494 | 132 | 3.75 | 412 | 3569 | 694 |
| Marian F32 CT2 | 30.433 | 29.736–31.135 | 260 / 336 / 336 | 127 | 3.87 | 550 | 3781 | 735 |
| SMALL-100 第三轮 | 9.397 | 9.254–9.646 | 779 / 1394 / 1674 | 403 | 3.78 | 1850 | 1168 | 286 |
| SMALL-100 第四轮 | 9.143 | 9.072–9.695 | 800 / 1391 / 1655 | 413 | 3.77 | 1848 | 1136 | 279 |
| SMALL-100 CT2 | 8.684 | 8.622–8.879 | 892 / 1151 / 1151 | 448 | 3.89 | 2179 | 1079 | 265 |
| M2M100-418M 第三轮 | 5.013 | 4.820–5.115 | 1432 / 2661 / 3161 | 764 | 3.83 | 2762 | 623 | 158 |
| M2M100-418M 第四轮 | 5.035 | 5.019–5.131 | 1412 / 2580 / 3142 | 745 | 3.80 | 2766 | 626 | 159 |
| M2M100-418M CT2 | 4.649 | 4.507–4.781 | 1729 / 2081 / 2081 | 842 | 3.91 | 3380 | 578 | 147 |

每列分别取三轮中位数。三方 27 个进程的 2,700 次请求全部完成。900 个对应位置的译文、生成词元、输入长度、输出长度和停止状态均相同。原生记录含源长度，源词元另有[此前核对](../encoder/source-ids.json)。[原生逐请求数据](native/) · [CT2 逐请求数据](ct2/dev/) · [复算表](rounds.csv)

- Marian F32 三轮吞吐均提升，按两版吞吐中位数计算提高 42.95%，P95 降低 31.27%，每句 CPU 时间降低 30.66%。超过预设的 20% 提速目标。相对 CT2 的吞吐比为 0.944，P95 仍高 37.2%。
- SMALL-100 和 418M 三轮吞吐均高于同轮 CT2，中位数比分别为 1.053 和 1.083，P95 分别高 20.9% 和 24.0%。相对第三轮，SMALL-100 前两轮较慢、最后一次较快，中位数下降 2.71%，CPU 毫秒/句增加 2.4%。418M 吞吐提高 0.44%，P95 降低 3.0%。
- 按每轮整句 P95 低于 2 秒的标准，Marian 和 SMALL-100 通过本次八路短测，418M 最慢一轮为 2,601 毫秒。三款均未达到 CT2 吞吐的 1.2 倍。

将整句交付期限设为 2 秒时，Marian 和 SMALL-100 的三方每轮 100 句都按时交付。418M 第三轮按时完成 81、81、86 句，第四轮完成 82、82、84 句，CT2 为 84、92、92 句。各轮按时成功数除以整轮墙钟，三方中位数分别为 4.061、4.129、4.277 句/秒。按此期限衡量，第四轮 418M 的有效吞吐低于 CT2 约 3.5%。

| 模型，第三轮 → 第四轮 | 加载毫秒 | 首次翻译毫秒 | 100 句累计分配 MiB | 受控预算峰值 MiB |
| --- | ---: | ---: | ---: | ---: |
| Marian F32 | 74 → 75 | 323 → 299 | 154.4 → 233.4 | 571.2 → 600.5 |
| SMALL-100 | 1,065 → 1,048 | 988 → 930 | 322.4 → 280.9 | 2,122.8 → 2,123.2 |
| M2M100-418M | 551 → 533 | 1,422 → 1,414 | 1,132.6 → 1,075.4 | 3,364.4 → 3,362.9 |

累计分配含整轮内已回收的托管对象，进程峰值包括映射权重触及的页面。首次翻译取独立预热集第一句。模型卸载后所有 C# 计时进程的剩余受控预算为零。

### 短句和长句

按[参考分词长度](../reference/data/dev.en-zh.jsonl)的五组分别取 20 句，每轮使用第 19 个有序延迟作为组内 P95，再对三轮取中位数。不同模型实际源词元范围有重叠。各组都来自同一组混合流量，CT2 的短句也会等整批返回。表中为最短组和最长组，单位为毫秒。[五组逐轮记录](lengths.csv)

| 模型 | q1 第三轮 / 第四轮 / CT2 | q5 第三轮 / 第四轮 / CT2 |
| --- | ---: | ---: |
| Marian F32 | 369 / 225 / 336 | 716 / 494 / 336 |
| SMALL-100 | 651 / 692 / 1,151 | 1,674 / 1,655 / 1,151 |
| M2M100-418M | 1,109 / 1,093 / 2,003 | 3,161 / 3,142 / 2,081 |

三款模型在最短组的 P95 都低于 CT2，在最长组都高于 CT2。Marian 的最长组实际含 31–65 个源词元，比上一版少 222 毫秒，仍比 CT2 多 158 毫秒。下一轮可在诊断构建里按剩余活跃行数记录每个生成步的队列等待、词表组宽和内部投影时间，重点观察长句在同批短句退出后的表现。SMALL-100 需单独比较四会话与八会话触发门槛，检查降低累计分配和保持短句吞吐之间的取舍。

## 实现与取舍

1. 对照 [CT2 4.9.3 贪心解码](https://github.com/OpenNMT/CTranslate2/blob/v4.9.3/src/decoding.cc#L858-L987)及[上轮后端日志](../round3/backend.json)，Marian 的内部 QKV 和 FFN 出现 1536×8×512 与 2048×8×512 的矩阵，末层词表为 65000×8×512。原版 Maomi 只有最后的词表扫描能复用权重。本轮[六层同一步计算](../../../src/Maomi.LLM.Runtime.Translation.Marian/MarianModel.Batch.cs)每次取两到三条就绪请求，内部投影共享读取，每行独立执行自注意力和交叉注意力。词表仍可组合八行，65,001 列全部检查有限性，最后一个填充列排除在选词之外。
2. [Marian F32 内核](../../../src/Maomi.LLM.Runtime.Translation.Marian/MarianF32.cs)为 512、2048 两个宽度生成 AVX2/FMA 代码。单行同时累加八列，多行主循环用三行四列。依次归约八个通道，保持原始 F32 运算次序。并行投影按权重分片约束输出列，按完整行跨度定位目标。通用适配器的兼容矩阵也能使用此内核。FMA 关闭或不支持 AVX2 时回退到已有实现。
3. [共享队列源码](../../../src/ModelKernels/DecoderBatch.cs)由两个模型包分别编译。活跃词表请求数超过 CPU 许可数时，单投影线程会话可以把新行放入整步队列。已提交的行继续处理，即使其他行此时取消。门槛计入只参与词表投影的多线程会话，因此混合配置可能出现单行重算。队列上限八行，下次获得许可即可取行，无定时等待。只有请求自身向 Core 缓存事务写入本步结果。组内出现非有限值或计算者退出时，其余行能独立重算。
4. [Runtime 工作循环](../../../src/Maomi.LLM.Runtime/Inference/InferenceRuntime.Execution.cs)单工作线程让出后直接检查就绪队列，避免向已满的唤醒信号量重复发送通知。外部提交和关闭仍发出唤醒信号。调优集的吞吐收益随轮次波动，不能把组合优化的差值全算给调度器。
5. Marian F32 在 AVX2 下每模型预留 24 KiB，每请求额外预留 2,560 字节给词表。单投影线程在第三轮基础上再预留 3.75 MiB 加 3,072 字节。按 16 词元实际分块，每块 384 KiB，只补读镜像缺少的历史。手动设置 `MaxOperationStateBytes` 时，每个此类请求至少需要 31.75 MiB 加 5,632 字节。运行时的持久自注意力缓存和 1 MiB 工作区单独计费。参见 [Marian 示例](../../../src/Maomi.LLM.Runtime.Translation.Marian/README.md)和[多语示例](../../../src/Maomi.LLM.Runtime.Translation.M2M100/README.md)。

## 逐项调优

独立 40 句英译中调优集。每列为一组构建，按轮号重新排列语料。各阶段原始记录分别见[整步计算](pilot/)、[活跃门槛](gates/)和[单句并行](stride/)。

| Marian 八会话，句/秒 | 第三轮 | 六层整步合批 | 再加专用 F32 内核 | 再改单 worker 唤醒 |
| --- | ---: | ---: | ---: | ---: |
| 第一次 | 17.464 | 21.277 | 22.439 | 24.044 |
| 第二次 | 18.062 | 21.336 | 23.668 | 22.297 |

四会话加门槛前后，Marian 从 15.600 提升到 16.132，SMALL-100 从 6.301 提升到 6.418，418M 从 2.931 降到 2.889 句/秒。418M 这次 40 句累计分配从 490.4 MB 降到 332.0 MB。八会话 418M 从 4.690 降到 4.608。单句四线程的 Marian 并行分片接入前为 7.468、7.745，接入后为 7.883、8.001 句/秒。以上用于选型。

[独立插桩](probe.py)在临时源码副本运行。逐句检查编码末层与解码每个位置的 F32 原始字节，按位置汇总 SHA-256。40 句、995 个生成步的[摘要](hidden.json)全部一致。第三轮全为单行。本轮单行 181 次、双行 95 次、三行 208 次，814 个生成步参与合批，占 81.8%。正式速度进程关闭插桩。

## 单用户与不同会话数

[调优集](scale/)每轮 40 句。八客户端四会话为三轮中位数，单路和 32 路分别测一轮。单路使用一个会话和四个投影线程。32 路使用八个会话，每会话单投影线程。整句 P95 包含等待空闲会话的时间。

| 模型，第三轮 → 第四轮 | 单路句/秒 | 单路 P95 毫秒 | 八路四会话句/秒 | 八路四会话 P95 毫秒 | 32 路句/秒 | 32 路 P95 毫秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Marian F32 | 7.579 → 8.065 | 324 → 299 | 13.597 → 15.201 | 762 → 745 | 17.386 → 24.521 | 1,710 → 1,220 |
| SMALL-100 | 3.650 → 3.568 | 471 → 476 | 5.697 → 5.693 | 1,791 → 1,722 | 8.977 → 9.048 | 3,619 → 3,664 |
| M2M100-418M | 1.980 → 1.991 | 869 → 873 | 2.773 → 2.770 | 3,602 → 3,610 | 4.717 → 4.722 | 6,880 → 6,945 |

四会话下，Marian 三轮吞吐均提高。SMALL-100 和 418M 的中位吞吐变化不到 0.2%，40 句累计托管分配中位数分别由 229.0 降到 115.3 MB、544.1 降到 331.0 MB。418M 的等待会话 P95 由 1,737 增到 1,783 毫秒，逐请求扣除等待后取 P95 则由 2,115 增到 2,174 毫秒。两个分位数分别计算。单句 SMALL-100 此次吞吐下降 2.2%。32 路时两款多语模型的 P95 均略有上升，超过 3 秒。32 路档位每次只有 40 句，主要反映突发排队。

## 长文流式回放

[文档程序](Documents/Program.cs)引用正式构建的 DLL。在同一个模型和一个八工作线程的 Runtime 上创建八个会话，四个许可，每会话一个投影线程。使用 [三篇原文](../reference/data/long.en-zh.jsonl)及[句界](../reference/data/segments.en-zh.jsonl)，每篇 32 句。按给定边界从全文切片，校验字符和顺序，逐句独立翻译，按段落编号拼接。每篇自切分起计时至拼接完成，各篇串行处理，篇内动态补入。该任务提供句界，模型只接收单句。

| 文档 | 分句后源词元合计 | 生成词元 | 第三轮毫秒 | 第四轮毫秒 |
| --- | ---: | ---: | ---: | ---: |
| extracts.0 | 1,041 | 852 | 1,946 | 1,525 |
| extracts.1 | 871 | 664 | 1,542 | 1,157 |
| extracts.2 | 898 | 724 | 1,506 | 1,116 |

[三次交替测量](documents-data/)总耗时中位数从 5.019 秒降到 3.798 秒，减少 24.3%。每次各篇使用固定句序。两版全部 576 个分句结果完整，逐句词元、文本、终止状态和拼接结果一致。各版汇总三次共 288 句，从提交至读到首个词元 ID 的中位数从 48.11 降到 40.53 毫秒，相邻词元 ID 的观测间隔中位数从 13.85 降到 9.37 毫秒，收到可显示的完整译文从 349.32 降到 257.14 毫秒。事件包含十进制词元 ID 和 EOS，程序逐个核对与最终输出的一致性。事件读取延迟受消费者调度影响。

## 留出集精度和已知问题

FLORES-200 devtest 与第三轮同方向、同布局逐行核对。五组各 1,012 条，完整生成词元 ID、输入与输出长度、译文和终止状态均一致。5,054 条正常完成，原有 6 条超限在相同位置。数字、重复片段和目标文字的自动检查标记相同。按[评分脚本](../reference/score.py)将超限译文视为空串纳入评分。SacreBLEU 2.5.1，中文目标使用 zh，英文使用 13a，chrF 为字符 6 阶、β=2。分数和签名保存在各组报告中。

| 模型 | 方向 | 成功 | BLEU | chrF | 原有超限行号 |
| --- | --- | ---: | ---: | ---: | --- |
| [Marian F32](quality/marian-f32.en-zh.audit.json) | en-zh | 1012/1012 | 31.841 | 28.548 | 无 |
| [SMALL-100](quality/small100.en-zh.audit.json) | en-zh | 1011/1012 | 27.139 | 25.026 | 465 |
| [SMALL-100](quality/small100.zh-en.audit.json) | zh-en | 1011/1012 | 19.976 | 50.043 | 83 |
| [M2M100-418M](quality/m2m100.en-zh.audit.json) | en-zh | 1009/1012 | 27.193 | 25.083 | 4、273、361 |
| [M2M100-418M](quality/m2m100.zh-en.audit.json) | zh-en | 1011/1012 | 19.181 | 49.910 | 341 |

五组质量回放分配到不同逻辑 CPU 集，部分共享物理核，与正式测速分时进行。质量进程的耗时仅用于调度。原生八路和 CT2 的逐词元比较范围为主表的 100 句三轮，完整留出集比较的是两版原生实现。原有翻译缺陷可查[汇总](../RESULTS.md)。

## 验证与复现

[本地测试记录](tests.txt)包括 Runtime 全部 291 个测试和 M2M100 的并行、工作区测试。[F32 测试](../../../tests/Maomi.LLM.Runtime.Tests/Models/MarianF32Tests.cs)逐位比对 512 与 2048 通道连续输出和分片写入，检查保护值、词表边界、非法步幅、取消和回退。[队列回归](../../../tests/Maomi.LLM.Runtime.Tests/Models/MarianParallelTests.cs)覆盖 2→3→2→3 活跃请求切换、16 词元分块边界、最后一个词元、排队和计算中的取消、独立重试。[包消费者](../encoder/Consumer.cs.in)在 .NET 8、9、10、11 上使用本地 NuGet 源和真实权重，额外在 .NET 11 关闭 FMA、禁用 AVX2 回退标量，检查少一字节的预算、并发首载以及释放。Marian 三会话共用一个工作线程和两个计算许可，第 2 个词元后取消中间请求，核对另外两行、流式 ID、缓存回滚与同一会话重试。[运行记录](consumer.txt) · [中英文页面示例的运行结果](example.txt)

[复算脚本](verify.py)核对了 89 份速度记录中的 5,180 次完整翻译，另行核对长文和 devtest。中英文站点的下载页、翻译专文、性能与复算附录共八页完成本地预览。检查了 37 个相关链接、两份 57 行数据、图表加载和 390 像素宽视图。

使用[原有模型和环境](../README.md)。在包含本轮所有新增文件的完整源码副本中应用 [baseline.patch](baseline.patch) 还原第三轮推理代码，在本轮工作树单独构建第四轮。正式测量的 DLL 摘要见 [builds.json](builds.json)。测速完成后仅更新了两个适配器的 XML 说明，构建路径和注释可能改变二进制摘要。保留原数据。复算使用最后一行，重测时在全新实验副本中使用空的结果目录，移出原来的 `builds.json`，脚本会为新构建生成回执。已有单轮结果会被复用。

```powershell
$bench = 'benchmarks/Translation.Cpu'
$refPython = 'G:/mt-lab/ref/venv/Scripts/python.exe'
# 第三轮副本
git apply "$bench/round4/baseline.patch"
dotnet build "$bench/Runner" -c Release --artifacts-path G:/mt-lab/r3final -p:PackedM2M=true -p:PackedMarian=true -p:BatchedMarian=true -p:BatchedM2M=true -p:NuGetAudit=false
# 第四轮工作树
dotnet build "$bench/Runner" -c Release --artifacts-path G:/mt-lab/r4final -p:PackedM2M=true -p:PackedMarian=true -p:BatchedMarian=true -p:BatchedM2M=true -p:NuGetAudit=false
& $refPython -B "$bench/round4/series.py" measure
& $refPython -B "$bench/round4/series.py" scale
python -B "$bench/round4/probe.py"
python -B "$bench/round4/documents.py"
python -B "$bench/round4/series.py" m2m100 --direction zh-en --mask 85
python -B "$bench/round4/series.py" m2m100 --direction en-zh --mask 21760
python -B "$bench/round4/series.py" small100 --direction en-zh --mask 983040
python -B "$bench/round4/series.py" small100 --direction zh-en --mask 170
python -B "$bench/round4/series.py" marian-f32 --mask 43520
python -B "$bench/encoder/consume.py" G:/mt-lab/r4packages G:/models/maomi-bench --batch-m2m
dotnet build tests/Maomi.LLM.M2M100.Tests -c Release --artifacts-path G:/mt-lab/r4tests -p:NuGetAudit=false
dotnet G:/mt-lab/r4tests/bin/Maomi.LLM.M2M100.Tests/release/Maomi.LLM.M2M100.Tests.dll --parallel
dotnet G:/mt-lab/r4tests/bin/Maomi.LLM.M2M100.Tests/release/Maomi.LLM.M2M100.Tests.dll --workspace
dotnet build tests/Maomi.LLM.Runtime.Tests -c Release --artifacts-path G:/mt-lab/r4runtime -p:NuGetAudit=false
dotnet G:/mt-lab/r4runtime/bin/Maomi.LLM.Runtime.Tests/release/Maomi.LLM.Runtime.Tests.dll --suite all --fixtures tests/fixtures
& $refPython -B "$bench/round4/verify.py"
```

复现消融时，在单独的第四轮副本中依次应用 [no-stride.patch](no-stride.patch)、[no-gate.patch](no-gate.patch)、[no-wake-change.patch](no-wake-change.patch)、[no-tile.patch](no-tile.patch)。每一步按相同选项构建 Runner，产物依次放在 `G:/mt-lab/r4gate`、`r4idle`、`r4tile1`、`r4group`。这些候选只用于调优。按下列命令生成对应的记录后运行复算脚本。

```powershell
python -B "$bench/run.py" --versions r3final r4group r4tile1 r4idle --models marian-f32 --beam 1 --clients 8 --workers 8 --rounds 2 --split tune --output round4/pilot
python -B "$bench/run.py" --versions r3final r4idle r4gate --models marian-f32 small100 m2m100 --beam 1 --clients 8 --workers 4 --rounds 1 --split tune --output round4/gates
python -B "$bench/run.py" --versions r3final r4idle r4gate --models marian-f32 small100 m2m100 --beam 1 --clients 8 --workers 8 --rounds 1 --split tune --output round4/gates
python -B "$bench/run.py" --versions r3final r4gate r4final --models marian-f32 --beam 1 --clients 1 --workers 4 --rounds 2 --split tune --output round4/stride
```
