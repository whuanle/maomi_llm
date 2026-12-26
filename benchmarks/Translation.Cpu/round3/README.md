# 第三轮 CPU 翻译对照

以第二轮最终 `BatchedAdapter` 为基线。固定四核八路，同源 F32 对照下，SMALL-100 和 M2M100-418M 的完整译文吞吐达到 CTranslate2 4.9.3 的 1.099 和 1.045 倍。Marian F32 达到 0.690 倍。三款的 P95 仍有差距。先用 40 条调优输入选型，再用独立的 dev100 三轮轮换测量与 devtest 验收。

[原生 C# 示例](../../../src/Maomi.LLM.Runtime.Translation.M2M100/README.md)使用 `M2M100TranslationRuntime.BatchedAdapter`，对同一个模型实例建立八个独立会话，每个会话设 `MaxProjectionThreads = 1`，加载器设 `MaxCpuConcurrency = 4`。示例代码为方便阅读只创建两个会话，正式驱动见 [Runner](../Runner/Program.cs)。

## 四核、八个不同请求

2026 年 12 月 26 日，Windows 11 x64、i5-13600KF，固定逻辑 CPU 0、2、4、6。工作树 `G:/maomi-translation`，分支 `codex/translation-cpu-20261223`。基线包括 `f081789` 后[第二轮](../round2/README.md)的未提交改动。两组 C# 使用 .NET 11.0.0 Release JIT、关闭分层编译、AVX2/FMA，同一个加载实例、四个计算许可、八个独立的 `BatchedAdapter` 会话、每会话一个投影线程。CT2 4.9.3 采用[前轮调优配置](../reference/converted-batched/selection.json)，单实例四线程、批量八句，按[转换回执](../reference/conversion/)检查同源 F32 权重。原生[权重](../encoder/weights.json)分别为 Marian F32 GGUF、原始 SMALL-100 和导出的 M2M100-418M。

[运行脚本](series.py)以 20261223 加轮号打乱相同的 100 条 FLORES-200 dev 英译中输入。每进程另用 10 句预热，三方轮换出场顺序并持有同一排他锁。贪心解码，最多 160 个生成词元，418M 首位强制目标语言。完整请求包括排队、分词、编码、生成和反分词。C# 连续补入新句，[CT2 驱动](../reference/batch_ct2.py)收满八条或到达尾批时一次提交，整批返回。两种交付方式会影响尾部延迟。表中各列为三轮中位数，每轮 P99 只有 100 条。八路结果适用于本地 C# 接口，Web 的 SMALL-100 仍注册四会话 `PackedAdapter`。

| 模型与构建 | 句/秒 | 三轮范围 | P50 / P95 / P99 毫秒 | CPU 毫秒/句 | 平均核数 | 峰值 MiB | 源字符/秒 | 生成词元/秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SMALL-100 上一版 | 7.386 | 7.275–7.595 | 988 / 1759 / 2131 | 513 | 3.81 | 1786 | 918 | 225 |
| SMALL-100 本轮 | 9.487 | 9.321–9.492 | 777 / 1421 / 1624 | 403 | 3.82 | 1852 | 1179 | 289 |
| SMALL-100 CT2 | 8.631 | 8.270–8.718 | 907 / 1230 / 1230 | 452 | 3.88 | 2179 | 1072 | 263 |
| 418M 上一版 | 3.636 | 3.616–3.745 | 1938 / 3658 / 4303 | 1050 | 3.83 | 2692 | 452 | 115 |
| 418M 本轮 | 4.927 | 4.861–4.953 | 1432 / 2655 / 3146 | 766 | 3.77 | 2799 | 612 | 156 |
| 418M CT2 | 4.717 | 4.646–4.828 | 1697 / 2071 / 2071 | 832 | 3.92 | 3380 | 586 | 149 |
| Marian F32 上一版 | 19.225 | 17.568–19.275 | 367 / 708 / 767 | 201 | 3.84 | 419 | 2389 | 464 |
| Marian F32 本轮 | 19.871 | 15.526–20.255 | 357 / 648 / 775 | 193 | 3.84 | 404 | 2469 | 480 |
| Marian F32 CT2 | 28.805 | 25.005–29.910 | 267 / 365 / 365 | 134 | 3.85 | 550 | 3579 | 696 |

- SMALL-100 和 418M 相对上一版的吞吐增加 28.45% 和 35.52%，每句 CPU 时间降低 21.44% 和 27.09%。相对 CT2 达到 1.099 和 1.045 倍，三轮都领先。两款的 P95 仍高于 CT2 15.5% 和 28.2%。按每轮 P95 均低于 2 秒验收，八路的 SMALL-100 和 Marian F32 达标。
- 三款模型均未达到 CT2 的 1.2 倍。Marian 约为 CT2 的 0.690 倍，只改了选词。第三轮的上一版和新版平均占核分别为 3.54 和 3.11，新版吞吐下降约 11.6%，该轮也保留在中位数统计里。处理器占用变化使这项吞吐收益仍有不确定性。
- 所有 27 轮的 2,700 次请求均完整成功。按 900 个对应位置核对三方源长度、生成词元 ID、长度、译文、限制标记和状态，均一致。原生计时接口只有源长度，源词元 ID 见[前轮独立核对](../encoder/source-ids.json)。[逐请求原生记录](native/) · [CT2 记录](ct2/dev/) · [各轮数据](rounds.csv)

## 从上游定位到模型专用实现

核对 OpenNMT/CTranslate2 的 `v4.9.3`，提交 `d2922925f438c7056d6a746f409333a9b509ecee`。使用 [backend.py](backend.py) 另开进程，在 8 行、每行 3 个源词元的诊断中启用 CT2 和 MKL 日志。[后端回执](backend.json)确认 AVX2、float32、oneMKL 2025 Update 3、四线程。诊断只用于确认形状，正式计时使用上面的不同请求。

1. 上游[贪心解码](https://github.com/OpenNMT/CTranslate2/blob/v4.9.3/src/decoding.cc#L858-L987)每步让全部存活行通过解码器，按未完成索引收缩状态。其[注意力](https://github.com/OpenNMT/CTranslate2/blob/v4.9.3/src/layers/attention.cc#L479-L519)复用交叉 K/V。[打包规则](https://github.com/OpenNMT/CTranslate2/blob/v4.9.3/src/models/transformer.cc#L44-L53)排除末层 projection。[MKL 调用](https://github.com/OpenNMT/CTranslate2/blob/v4.9.3/src/cpu/primitives.cc#L660-L687)在 418M 的内部层实测出现了 3072×8×1024 和 4096×8×1024 的预打包计算，末层为 128112×8×1024 的普通 SGEMM。
2. 前轮原生实现已经复用每句的交叉 K/V，但仅在最后一层组队。现在[整步合批](../../../src/Maomi.LLM.Runtime.Translation.M2M100/M2M100Model.Batch.cs)同时推进最多三条就绪请求。每层的 Q、K、V、输出和两层前馈投影复用紧凑权重，每个请求独立计算自注意力及交叉注意力。每步重新组队，完成的请求直接退出。来源、位置、方向和生成上限可以不同。强制词元、跟踪和单请求可执行原路径。
3. [模型内队列](../../../src/Maomi.LLM.Runtime.Translation.M2M100/M2M100DecoderBatch.cs)最多等待八行。下次获得计算许可就取就绪行，每位参与者仅提交自己的缓存事务。没有伙伴、队满、计算者中断或批内数值异常时，各行可独立重算。取消时清除工作数组并丢弃迟到结果。镜像按 16 个词元分块，仅补读强制步骤及上次单行执行留下的缺口。
4. 上游[CPU Top1](https://github.com/OpenNMT/CTranslate2/blob/v4.9.3/src/ops/topk_cpu.cc#L23-L32)按行并行。我们的[共享选词](../../../src/ModelKernels/VocabularyBatch.cs)沿用每次 1,024 列的任务，直接在参与者的工作区内检查非有限值与块内最大值，最后按词表顺序合并每块的首个最大项。Marian 的末列 padding 排除，M2M100 的最后 112 列参与。共享源码由两个模型包分别编译。
5. [编码器专用内核](../../../src/Maomi.LLM.Runtime.Translation.M2M100/M2M100EncoderProjection.cs)在多行 AVX2/FMA 投影中取三行四列，4096 通道的矩阵按 1024 通道分块。24 行的八路累加值暂存在 3 KiB 栈空间，四列转置后逐通道归约。保持原 FMA 与水平相加顺序。此路径也适用于普通适配器的兼容矩阵。独立 .NET 11 反汇编中，两个宽度的三行热循环各有 12 条 FMA，循环内没有栈访问。

## 逐项调优和资源代价

[调优集记录](pilot/)采用独立的 40 句，各配置一次，数值用于选型。首个基线期间曾在同机进行短暂的 CT2 后端诊断。正式结果使用单独的三轮复测。

| 句/秒 | 上一版 | 分块选词 | 再加编码器 | 逐层合并 FFN | 整步两行 | 整步三行 | 最终分块 KV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SMALL-100 | 6.914 | 7.273 | 7.561 | 8.372 | 8.353 | 8.926 | 8.736 |
| 418M | 3.295 | 3.502 | 3.619 | 3.540 | 4.350 | 4.534 | 4.545 |

逐层 FFN 在 418M 的 12 层之间需要反复交接，在这组请求中比只加编码器慢。逐词元组队把一次合作延伸到全部层。三行整步候选按最大长度一次分配，最终版在需要时扩展镜像，SMALL-100 的调优吞吐略低。40 请求累计托管分配从 253.2 降到 154.2 MB，418M 从 948.5 降到 539.3 MB。Marian F32 的四次调优依次为 17.276、15.813、17.918、17.935 句/秒。后两次使用相同的 Marian 计算逻辑。

[独立诊断](probe.py)用同一批 40 条调优输入，把每句末层编码结果和每个位置归一化后的 F32 解码向量按原始字节取 SHA-256，按位置顺序再汇总到各自的源句 ID。两款共 80 份编码结果与 2,541 个解码步的[摘要](hidden.json)全部相同。SMALL-100 有 229 次单行、135 次双行、245 次三行，81.4% 的生成步参与了合批。418M 分别有 324、163、219 次，75.2% 参与合批。418M 的 324 次单行包含 40 次必需的强制语言步。该诊断按真实生成前缀比对，最终生成 ID 一致使两版的每个前缀可对齐。

| 模型 | 上一版 → 本轮加载毫秒 | 首次翻译毫秒 | 100 句累计托管分配 MiB | 受控预算峰值 MiB |
| --- | ---: | ---: | ---: | ---: |
| SMALL-100 | 1073 → 1055 | 1079 → 1044 | 204.0 → 326.5 | 2097.0 → 2122.8 |
| 418M | 553 → 551 | 1397 → 1516 | 705.2 → 1124.0 | 3246.8 → 3362.9 |
| Marian F32 | 75 → 76 | 331 → 331 | 165.4 → 148.1 | 572.5 → 570.8 |

分块选词把 M2M100 的模型级额外预留由 4,136,448 降到 44,928 字节，Marian 由 2,112 KiB 降到 24 KiB。相对紧凑单行路径，多语词表队列仍需每请求 4,608 字节。启用单投影线程的整步批处理还要预留 5,120 字节以及 3.75 MiB 或 15 MiB 的镜像上限。每个原生进程卸载后剩余受控预算均为零。

## 单句和不同会话数

[调优集复测](scale/)每档只跑一轮 40 句，作为回退检查。单用户使用一个会话和四个投影线程。八客户端四会话和 32 客户端八会话的每个会话有一个投影线程。整句延迟包含排队。

| 模型 | 1 路句/秒 | 1 路 P95 毫秒 | 8 路 4 会话句/秒 | 8 路 4 会话 P95 毫秒 | 32 路 8 会话句/秒 | 32 路 P95 毫秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SMALL-100 | 3.508 → 3.573 | 480 → 470 | 6.014 → 5.459 | 1723 → 2087 | 6.975 → 8.552 | 4744 → 3910 |
| 418M | 1.995 → 1.954 | 821 → 849 | 2.784 → 2.822 | 3740 → 3739 | 3.343 → 4.348 | 10084 → 7713 |
| Marian F32 | 7.560 → 7.624 | 305 → 314 | 14.534 → 13.131 | 756 → 786 | 16.910 → 17.254 | 1789 → 1721 |

四会话的 SMALL-100 和 Marian F32 吞吐分别下降约 9.2% 和 9.7%。单路 418M 也有约 2.1% 的回退。单行和较低并发的收益缺乏稳定证据。32 路下两款多语模型都提高了吞吐，整句 P95 仍超过 3 秒。本轮没有重跑 Linux、HTTP、长文或其余模型，其他结果见[前轮报告](../RESULTS.md)。

## 留出集质量

使用 FLORES-200 devtest，每组 1,012 对。按[评分脚本](../reference/score.py)计算 SacreBLEU 2.5.1，中文目标用 zh，英文目标用 13a，chrF 使用字符 6 阶、β=2。达到上限的译文按空串计入。多语模型与第二轮最终版对比，Marian 与前轮同布局的 [F32 合批记录](../encoder/quality/marian-f32.en-zh.devtest.batched.json)对比。全部 5,060 个对应位置的生成 ID、译文、输入长度、输出长度和停止状态逐项相同，5,054 条正常完成。原有 6 条超限仍在相同行号。数字、重复片段和目标文字检查标记与基线相同。

| 模型 | 方向 | 成功 | BLEU | chrF | 原有超限行号 |
| --- | --- | ---: | ---: | ---: | --- |
| [SMALL-100](quality/small100.en-zh.audit.json) | en-zh | 1011/1012 | 27.139 | 25.026 | 465 |
| [SMALL-100](quality/small100.zh-en.audit.json) | zh-en | 1011/1012 | 19.976 | 50.043 | 83 |
| [M2M100-418M](quality/m2m100.en-zh.audit.json) | en-zh | 1009/1012 | 27.193 | 25.083 | 4、273、361 |
| [M2M100-418M](quality/m2m100.zh-en.audit.json) | zh-en | 1011/1012 | 19.181 | 49.910 | 341 |
| [Marian F32](quality/marian-f32.en-zh.audit.json) | en-zh | 1012/1012 | 31.841 | 28.548 | 无 |

质量进程分别使用掩码 85、21760、983040、43520，在同机并行运行，仅用于检查输出。各份报告保留实际构建摘要、分词和评分签名。中英文站点的八个页面、35 个链接、两份 27 行下载数据和 390 像素宽视图均通过检查。

## 后续瓶颈

418M 三轮中最接近的一轮为 4.861 对 4.828 句/秒，约高 0.7%。需要在其他主机和持续负载下验证这点优势。相同轮次，418M 的整句 P95 为 2,767 对 2,071 毫秒。下一步可按请求记录每次排队和解码组大小，检查长句剩余部分的独占时间，以及减少等待行重复申请许可的收益。Marian F32 仍逐句执行六层解码器，其交叉注意力与末列填充需要独立验证。上游诊断中的 1536×8×512 计算可作为其多行 QKV 试验形状。

## 验证与复现

[投影与队列用例](tests.txt)覆盖 1024 和 4096 宽度、24 行分段边界、输入尾行、单行与多行逐位比较、非有限值、逆序提交的并列最大值、最后一个 K/V 元素、部分取消与失败重试。Runtime 的 translation 套件共 9 项通过。[包消费](consumer.txt)在 .NET 8–11 重放真实权重，.NET 11 增加单工作线程交替服务三个会话，收到第二个词元时取消中间行，并核对同批两行、流式 ID、缓存回滚和复用。另有禁用 FMA、禁用 AVX2、少一字节预算和并发首载检查。[中英文示例输出](example.txt)使用本地 NuGet 包。

在完整源码副本中使用[原有权重目录和环境](../README.md)。保存当前源文件，使用 [baseline.patch](baseline.patch) 在单独副本还原上一版生产推理，构建 Runner 到 `r3base`。在本轮源码构建到 `r3final`。按项目根目录分别执行下面命令，复算已有记录只用 verify.py。

```powershell
$bench = 'benchmarks/Translation.Cpu'
$refPython = 'G:/mt-lab/ref/venv/Scripts/python.exe'
# 独立基线副本
git apply "$bench/round3/baseline.patch"
dotnet build "$bench/Runner" -c Release --artifacts-path G:/mt-lab/r3base -p:PackedM2M=true -p:PackedMarian=true -p:BatchedMarian=true -p:BatchedM2M=true -p:NuGetAudit=false
# 本轮工作树
dotnet build "$bench/Runner" -c Release --artifacts-path G:/mt-lab/r3final -p:PackedM2M=true -p:PackedMarian=true -p:BatchedMarian=true -p:BatchedM2M=true -p:NuGetAudit=false
& $refPython -B "$bench/round3/backend.py"
& $refPython -B "$bench/round3/series.py" measure
& $refPython -B "$bench/round3/series.py" scale
python -B "$bench/round3/probe.py"
python -B "$bench/round3/series.py" m2m100 --direction zh-en --mask 85
python -B "$bench/round3/series.py" m2m100 --direction en-zh --mask 21760
python -B "$bench/round3/series.py" small100 --mask 983040
python -B "$bench/round3/series.py" marian-f32 --mask 43520
python -B "$bench/encoder/consume.py" G:/mt-lab/r3packages G:/models/maomi-bench --batch-m2m
& $refPython -B "$bench/round3/verify.py"
```

[运行脚本](series.py)和 [run.py](../run.py)会复用已存在的结果。重跑请使用新实验副本，保留历史记录。在独立的上一版副本上依次应用 [top.patch](top.patch)、[encoder.patch](encoder.patch) 得到分块选词和编码器候选。分别构建到 `r3top` 和 `r3enc`。其中 top 补丁采用后续等价的整数幅值变量命名，计时版的程序集摘要以 JSON 为准。基于编码器候选另开两个临时副本，一个使用 [ffn-only.patch](ffn-only.patch)，另一个使用 [pair.patch](pair.patch) 后再增加 [third-row.patch](third-row.patch)。依次构建到 `r3ff`、`r3pair` 和 `r3three`。这些诊断补丁只用于回放实验，最终源码增加了按需分块、独立重试、取消释放及按需计费。调优数据的完整命令如下。

```powershell
python -B "$bench/run.py" --versions r3base r3top r3enc r3ff r3pair r3three r3final --models small100 m2m100 --beam 1 --split tune --clients 8 --workers 8 --rounds 1 --output round3/pilot
python -B "$bench/run.py" --versions r3base r3top r3enc r3final --models marian-f32 --beam 1 --split tune --clients 8 --workers 8 --rounds 1 --output round3/pilot
dotnet build tests/Maomi.LLM.M2M100.Tests -c Release --artifacts-path G:/mt-lab/r3tests -p:NuGetAudit=false
dotnet G:/mt-lab/r3tests/bin/Maomi.LLM.M2M100.Tests/release/Maomi.LLM.M2M100.Tests.dll --parallel
dotnet G:/mt-lab/r3tests/bin/Maomi.LLM.M2M100.Tests/release/Maomi.LLM.M2M100.Tests.dll --workspace
dotnet build tests/Maomi.LLM.Runtime.Tests -c Release --artifacts-path G:/mt-lab/r3runtime -p:NuGetAudit=false
dotnet G:/mt-lab/r3runtime/bin/Maomi.LLM.Runtime.Tests/release/Maomi.LLM.Runtime.Tests.dll --suite translation --fixtures tests/fixtures
```

[verify.py](verify.py)重新核对随机排列、请求 ID、完整性、输出、CPU 掩码、线程与许可数、卸载预算、每轮耗时和分位数。63 份计时记录共 4,140 个请求位置。计时数据与质量进程分时运行。
