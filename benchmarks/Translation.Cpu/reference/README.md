# 翻译 CPU 独立参考与质量复核

2026-12-23 在 Intel Windows 和 AMD Linux 上实测。Windows 工作树为 G:\maomi-translation，C# 基线为 G:\maomi-translation-base。Windows 正式进程固定逻辑 CPU 0、2、4、6，同机进程用 G:\mt-lab\formal.lock 目录互斥。QingYi 的 CT2 八行留出集主对照也使用这四核。质量复核、转换和固定前缀诊断使用 12–15，CT2 双线程诊断使用 16、17 或 8、10。主机上另有其他核的工作负载，跨轮可能有内存带宽和频率波动。独立参考仅在基准目录运行。

## 样本身份

[Meta FLORES-200](https://github.com/facebookresearch/flores/blob/main/flores200/README.md) 原始压缩包 SHA-256 为 b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6，来源为 [NLLB Team 等，2022](https://arxiv.org/abs/2207.04672)。切分、抽样与摘编的数据按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 署名和相同方式共享。原始语言代码、逐文件摘要、各组边界与输出文件哈希见 [manifest.json](data/manifest.json)。沿用项目已有的原版 FLORES-200，行号从 1 起算。

- dev 997 行、devtest 1,012 行，英语 eng_Latn、简中 zho_Hans、日语 jpn_Jpan、法语 fra_Latn 均核对非空和行数。英语与其余三语、简中与日法语的双向共 10 个方向。四语先做 NFKC、casefold、去空白的文本重叠检查。dev 997 个对齐行均可用，devtest 各语言内部的规范化重复数均为 0。
- 先用固定种子 20261223 洗牌对齐行，按 125、250、500、122 行切成预热池、调优池、速度池、摘编池。以固定 QingYi SentencePiece 0.2.0 原文词元数的五分位数作分层边界，各层分别取 2、8、20 句，每方向共 10、40、100 条。不同方向的同一来源行可以平行复用，四种用途的原文行互斥。每轮在各自文件顺序上用 Python random.Random(20261223 + 轮序).shuffle 打乱，首轮编号 0。每个模型经发布者分词器套模板后的长度和小端 Int32 输入 ID 的 SHA-256 见 [lengths](lengths)，共 5,300 行。
- [cases.py](cases.py) 提供中英各 20 条项目自编业务句、4 条异常输入和 3 条长度探针。长度探针在方向标记及 EOS 加入后为 510、512、513，仅测边界。每方向另有 3 篇多段摘编，每篇从预留行取 32 句，8 段，每段 4 句。文档、段、句、行号见 segments 文件，4 条对话另有字幕编号和起止时间。摘编来自不同原文，只适合检查切分拼接、顺序、吞吐和对齐；连续语境需用业务段落与字幕复核。
- 评分按完整语料计算。未完成、超限、空结果都保留记录，在严格评分中对应空译文。SacreBLEU 2.5.1，简中用 zh、英法用 13a、日语用 ja-mecab；chrF 为字符阶数 6、词阶数 0、β=2，忽略空白。签名和逐句差异见 [audit](audit)。数字、重复片段和目标文字体系筛查仅作为人工复核线索。业务 literal 检查会把单位本地化和日期改写计为缺失，需结合译文判断。

## QingYi 同权重对照

本节的性能表来自本目录 formal/dev 和 formal/fifo 的独立参考测量，用于解释参数选择、排队及波动。单行优化阶段的 [final_series.py](../final_series.py) 在 [final](../final/) 中按 base → release → CT2、release → CT2 → base、CT2 → base → release 轮转。各轮使用相同的打乱排列，每次启动独立进程并预热。运行 summarize.py 时会逐轮核对 CT2 与独立测量的源 ID、输出 ID 和译文，并核对 base 与 release 的公开输出和停止条件。加入双行入口后，Windows 四核八路主表统一采用 [quiet](../quiet/) 的六组轮转结果。

从 [maximeIci/QingYi-MT-140M](https://huggingface.co/maximeIci/QingYi-MT-140M/tree/771fd312d54e50d406773ac18e44c28de602ebff) 加载四个文件，与 C# Weights 的长度和 SHA-256 对照。model.bin 共 141,899,552 字节，SHA-256 为 27684505978dfa1aa7f2a2dd391e7183111c5a65fb328b561b47b9c966291025。CTranslate2 4.9.3 明确指定 CPU，运行时返回 int8_float32，日志显示 AVX2、MKL、packed S8，进程线程 CPU 增量见每轮 threadCpuMs。GPU 枚举属于环境日志，模型加载设备见 cpu:0。

按 [Translator 接口](https://opennmt.net/CTranslate2/python/ctranslate2.Translator.html) 在原文分词完成后前插独立的方向词元，模型配置自动追加 EOS。生成上限 160、最少 1 个词元，默认 Beam 2，长度惩罚 1、重复惩罚 1.05、禁止重复四元组、sampling_topk=1，保留返回的 EOS 判定完成，记录输出 ID 与计数时去掉 EOS。计时包括原文分词、方向标签、完整自由生成、反分词和结果构造。回放的每项输入和输出、排队时间、整句毫秒均有独立记录。

按 [并行配置说明](https://opennmt.net/CTranslate2/parallel.html) 调优。8 路调优集依次试 4×1、2×2、1×4，单路试 1×4、1×2、1×1，以两方向完整句数之和除以两轮时间之和选配置。单路选 1×4，8、32 路选 4×1。每方向每轮先做独立 10 句预热。一个进程可持续服务多个方向和轮次，loadMs、loaded 与进程峰值是进程级数据，firstMs 为该方向本轮首条预热，只有进程第一轮对应模型加载后的首次请求。

| 方向 | 并发 | 吞吐中位及范围，句/秒 | P50 / P95 / P99，毫秒 | 每请求 CPU 毫秒 | 平均使用核数 | 1 秒内完成句/秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 英中 | 1 | 19.70（18.07–20.04） | 45.9 / 94.4 / 123.8 | 199.8 | 3.94 | 19.70 |
| 英中 | 8 | 30.37（29.86–32.07） | 246.1 / 347.5 / 419.1 | 125.0 | 3.81 | 30.37 |
| 英中 | 32 | 31.87（28.27–34.49） | 944.1 / 1088.8 / 1143.8 | 120.0 | 3.82 | 21.35 |
| 中英 | 1 | 16.69（14.09–17.51） | 56.4 / 93.1 / 116.5 | 237.8 | 3.91 | 16.69 |
| 中英 | 8 | 28.66（26.76–28.82） | 271.6 / 381.6 / 415.3 | 133.9 | 3.83 | 28.66 |
| 中英 | 32 | 28.26（26.96–30.40） | 1082.7 / 1215.2 / 1233.5 | 137.3 | 3.84 | 8.76 |

表内是每轮 100 句、3 轮各自计算后取中位数。P99 每轮来自第 99 个排序值。单路见 formal/dev，8、32 路采用 formal/fifo 的外层先进先出排队，各轮均 100/100 成功。1 秒是统计窗口。资格验证与调参结束后固定配置。顺序、成功数、每轮汇总、排队和逐请求扣除排队后的 P95 均由 [summarize.py](summarize.py) 复算，详见 [performance.json](audit/performance.json)。

后续 Windows 单句轮转的 [18 组核验](audit/final-series.json)覆盖 1、8、32 路、双向各三轮。CT2 与独立参考的 1,800 条源 ID、生成 ID、译文和停止条件相同，C# 原版与 release 的 1,800 条公开输出也相同。所有并发和轮次中，每 100 条英中有 25 条 C# 与 CT2 译文不同，中英有 19 条。八路英中的原版、release、CT2 单行吞吐中位分别为 5.560、25.305、18.106 句/秒，中英为 6.342、25.258、20.236。相较独立参考，轮转时的 CT2 单行吞吐明显偏低，完整合批对照见下节。

同一轮内按原文长度分成五组，每组 20 条，分别计算 P50、P95。8 路英中最短组与最长组的 P95 中位数为 263.5、419.1 毫秒，中英为 295.5、415.3 毫秒。这些延迟包含与其他长度请求共同排队的时间。

首轮实现使用 Python BoundedSemaphore。它允许刚完成的调用方在其他等待者之前再次取到许可，32 路的 P95 中位升至英中 3,046 毫秒、中英 3,164 毫秒。formal/dev 保留该对照。FIFO 修正后排队更均匀。两种队列的同一 Beam 和同一源 ID 均核对词元与停止一致。内存峰值按 Windows 进程 peak_wset 记录，FIFO 进程 309,018,624 字节，包含解释器、分词器、模型及工作区。

Linux 运行时，ct2.py 从进程已加载映射读取实际 libctranslate2*.so*，连同 Python 扩展文件一起写入 nativeBinaries 并计算 SHA-256。Linux 峰值工作集使用 getrusage(RUSAGE_SELF) 的 ru_maxrss，按 KiB 乘 1,024 换算为字节。

| 完整 devtest | 英中 BLEU | 英中 chrF | 中英 BLEU | 中英 chrF |
| --- | ---: | ---: | ---: | ---: |
| C# Beam 2 base / v4 / v5 | 31.3655 | 28.5151 | 22.4448 | 53.8326 |
| C# Beam 1 check | 30.9960 | 27.8544 | 21.9894 | 53.5698 |
| CT2 Beam 2 | 31.3927 | 28.5400 | 22.4139 | 53.7971 |
| CT2 Beam 1 | 30.9908 | 27.8420 | 21.9173 | 53.5579 |

四组每方向均完成 1,012 条。C# 从 Beam 2 改为贪心后，[英中](audit/greedy.devtest.en-zh.json)有 689 条译文变化，生成词元从 23,539 降到 23,340，[中英](audit/greedy.devtest.zh-en.json)有 544 条译文变化，生成词元从 28,905 降到 28,790。两个方向的 BLEU 和 chrF 均降低。C# 和 CT2 的贪心译文分别相差 221、161 条，Beam 2 译文分别相差 291、200 条。贪心验收使用 C# 公开输出，词元 ID 只在 CT2 报告中可查。

Windows 的八路贪心 dev100 单轮测试中，C# 原版与 check 的公开输出全部相同。[英中](audit/greedy.dev.en-zh.json)吞吐从 7.185 提高到 34.355 句/秒，[中英](audit/greedy.dev.zh-en.json)从 7.709 提高到 33.464 句/秒。CT2 在相同信号量调度下，八路吞吐中位为 Beam 1 的 36.28、33.09 和 Beam 2 的 32.55、30.58。C# 采用早期 check 构建，CT2 采用早期队列，正式合批对照另见下节。CT2 业务结果里，英中丢失原样 git status、ms 与换行，中英丢失换行。具体见 [英中](audit/ct2.business.en-zh.json) 和 [中英](audit/ct2.business.zh-en.json)。

[英中重放](audit/replay.devtest.en-zh.json) 和 [中英重放](audit/replay.devtest.zh-en.json) 逐条核对了输入、生成词元和输出。共 2,024 条，C# base、v4 与 v5 全部相同。每个构建的独立诊断都与对应正式计时报告核对了译文、输入长度、生成长度和终止条件。CT2 对 C# 的源 ID 差异为 0，生成 ID 差异为英中 292 条、中英 201 条，生成长度分别差 166、122 条。两方向各有一条词元序列不同但译文相同。首次差异位置从 0 起算，例如英中 devtest 第 1 行在位置 6 分别给出 C# 的 12158 和 CT2 的 18803，对应“老鼠”和“小鼠”。两者都出现了“糖尿病的非糖尿病”这一语义错误。

在 CT2 英中业务样本里，编号 03 的金额和订单号、09 的两种占位符、10 的链接与 14 的否定均保留。07 把命令改成“git状态”，08 把等待时间 250 ms 错译成“250米”，15 把 Stop! 错译成“走!”并合并了两行字幕，16 将列车换乘译成“转机”。中英 20 把咖啡的量词译成 glass。逐字检查只能发现其中一部分。

原版、release 与单行 CT2 的逐句对照见[英中评分](audit/paired.devtest.en-zh.json)和[中英评分](audit/paired.devtest.zh-en.json)。正式 release 与 v5、base 的 [英中报告](audit/release.devtest.en-zh.json) 和 [中英报告](audit/release.devtest.zh-en.json) 中，全部 2,024 条的译文、输入长度、生成长度、停止条件和状态一致。release 的公开 Runner 将源 ID 和生成 ID 留空，评分器将这两项列为 unavailable。另对照 [英中业务](audit/paired.business.en-zh.json) 与 [中英业务](audit/paired.business.zh-en.json)，base 与 check 共 40 条公开输出相同。CT2 对 C# 的译文差异分别为 1、3 条，07、08、15 的逐字检查结果在三个实现中相同。

## QingYi 合批对照

[batch_ct2.py](batch_ct2.py) 限制 8 个闭环客户，每个客户等自己的译文返回后才提交下一句。请求进入 FIFO 队列后，凑满批次或收到整轮最后一条才提交。每批用一次 translate_batch 处理真实多行。排队时间计算到批次进入工作线程，包含等待凑批的时间。各条的 batchEncodeMs、batchTranslateMs、batchDecodeMs 记录所在批次的总时间，重复字段只计一次。calls 列出每次实际提交的请求 ID。批量 8 时，100 条产生 12 次 8 行和最后一次 4 行调用。

固定 0、2、4、6，模型和 Beam 2 配置与单行相同。先测英中和中英各 40 条调优集，合并两个方向的成功数与耗时来比较吞吐。每格为句/秒。各档每个方向均完成 40 条。

| 每次提交行数 | 4×1 | 2×2 | 1×4 |
| --- | ---: | ---: | ---: |
| 1 | 23.398 | — | — |
| 2 | 30.762 | 26.429 | 19.228 |
| 4 | 20.374 | 31.341 | 25.094 |
| 8 | 12.889 | 21.559 | 32.036 |

按 [调优结果](batched/selection.json) 选择 8 行、1×4。再与单行 4×1 交替测试 3 轮 dev100，每轮按同一排列回放，12 轮均完成全部请求。下表各项取三轮中位数，范围给出最慢与最快的吞吐。单行和合批均通过相同的排队实现，独立于前面的单行计时。

| 方向和行数 | 吞吐及范围，句/秒 | P95 / 排队 P95，毫秒 | 每请求 CPU 毫秒 | BLEU / chrF |
| --- | ---: | ---: | ---: | ---: |
| 英中 1 行 | 24.182（24.121–25.240） | 444.1 / 227.4 | 154.1 | 29.5180 / 27.9238 |
| 英中 8 行 | 32.906（32.655–35.183） | 304.6 / 0.2 | 117.0 | 29.3318 / 27.7869 |
| 中英 1 行 | 23.412（21.991–24.044） | 468.5 / 241.8 | 162.2 | 23.4456 / 53.7727 |
| 中英 8 行 | 32.608（32.221–32.631） | 319.7 / 0.2 | 118.6 | 23.4356 / 53.8070 |

单行重测的 600 条与原 CT2 结果逐词元一致。批量 8 与单行比较，源 ID 全同，英中三轮生成 ID 分别差 6、7、5 条，译文差 5、6、5 条。中英生成 ID 和译文分别差 5、4、4 条。批内组合随轮序变化，译文也会变化。[逐批复核](batched/audit.json) 保留首次分歧词元及完整差异。

完整留出集用与开发集相同的 CT2 八行、单实例四线程、Beam 2 配置。另在 CPU 16、17 上以单实例两线程复测。核对[两线程与四线程](batched/diagnostic/threads.json)时，dev100 每方向 13 批，devtest 每方向 127 批，每一批的成员均相同，合计 2,224 条源 ID、生成 ID、长度、译文和停止条件一致。下表列出[四线程留出集](batched/devtest/)结果，两个方向各 1,012 条全部完成，各组源 ID 都相同。

| CT2 八行 devtest | BLEU / chrF | 对 CT2 单行的生成 ID / 译文 / 长度差异数 | 对 C# v5 的生成 ID / 译文 / 长度差异数 |
| --- | ---: | ---: | ---: |
| 英中 | 31.3445 / 28.4757 | 78 / 77 / 44 | 286 / 284 / 165 |
| 中英 | 22.4090 / 53.8005 | 59 / 59 / 36 | 193 / 192 / 120 |

C# 公开入口在 CPU 8、10 上分别以 1、2、8 行重放同一留出集。共 6,072 次请求全部完成，逐句状态、源长度、生成长度、译文和停止条件与 release 相同。批次编号和末批大小也逐条核对。公开 Runner 缺少源 ID 和生成 ID，另用 [RunBatch 诊断构建](../batch_replay.py) 逐条复查，双向 2,024 组源 ID、生成 ID、译文和停止条件与原版一致。见[英中](audit/native-batches.devtest.en-zh.json)和[中英](audit/native-batches.devtest.zh-en.json)。

[quiet_series.py](quiet_series.py) 用同一个独占窗口轮转原版 base、上一版 release、最新单句入口 pair、双行入口 double，以及使用同一排队实现的 CT2 单行和八行。前三个构建通过 Runner 调用单句公开入口。double 通过 Batch.dll 让四组客户端各提交两行。每轮起点依次后移一位，各进程单独预热。[复测审计](../quiet/audit.json)记录每轮顺序、语料和报告哈希、严格分数与逐句差异。36 轮各自 100 句全部完成。下表以各轮的中位数比较吞吐和 P95。

| Windows 八路 | base 句/秒 | release 句/秒 | pair 句/秒 | double 句/秒 | CT2 单行句/秒 | CT2 八行句/秒 | double / CT2 八行 P95，毫秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 英中 | 6.993 | 33.341 | 34.771 | 43.645 | 28.648 | 37.081 | 293.6 / 261.5 |
| 中英 | 6.707 | 36.536 | 36.304 | 47.615 | 32.032 | 40.958 | 226.3 / 254.7 |

双行 C# 相对 CT2 八行的吞吐分别为 1.177×、1.163×。英中 P95 高 32.1 毫秒，中英低 28.4 毫秒。四个 C# 构建或入口的公开输出在六组同序核对中全部一致。与双行 C# 比较，CT2 八行英中三轮分别有 25、26、26 条译文不同，中英每轮各 19 条。CT2 八行与单行的译文差异数和前面独立重测的结果一致。

### 四核八路的生成长度与速度口径

[dev_generation.py](dev_generation.py) 按 [capacity.py](../capacity.py) 所取的两台主机、两个方向、三轮各六组复核 [72 份逐句记录](audit/dev-generation.json)。每组 100 句全部成功。两台主机的单行调优均选 4 个工作线程、各用 1 个计算线程，八行均选 1 个工作线程、用 4 个计算线程。脚本检查选型文件、CPU 掩码、CT2 库和权重摘要、运行时精度、Beam 2 配置、同轮 ID 顺序、分词摘要和真实分批。每轮以 CT2 进程内各线程 CPU 时间增量之和为分母，前四个最忙线程在 Windows 合计占比最低 99.17%，Linux 按采样分辨率为 100%。各轮四个 C# 入口或构建的公开输出相同。下表按第 0、1、2 轮排列，单个数字表示三轮相同。词元数为 100 句正文合计，去掉结束标记。

| 主机、方向 | C# 词元 | CT2 单行词元 | CT2 八行词元 | CT2 单行与八行的 ID 差异句数 | 译文差异句数 | 长度差异句数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Windows 英中 | 2371 | 2361 | 2360、2358、2359 | 6、7、5 | 5、6、5 | 4、5、3 |
| Windows 中英 | 2740 | 2733 | 2736、2735、2735 | 5、4、4 | 5、4、4 | 5、4、4 |
| Linux 英中 | 2373 | 2365 | 2365 | 1 | 1 | 0 |
| Linux 中英 | 2739 | 2736 | 2736 | 1 | 1 | 0 |

同一译文也可能经过不同长度的生成。Windows 第 0 轮英中第 538 行，CT2 单行和八行都译成“如果一个人参观某地的目标是了解它的历史和文化,那么这种类型的旅游被称为文化旅游。”，第一个不同词元在下标 5，17702 变为 5625，总长由 18 变为 19。中英第 509 行在下标 1 由 472 变为 14602，开头从 “Awareness Missing” 变成 “Attention loss”，总长由 30 变为 28。逐句文件保留所有分歧的首次词元和字符下标，均从 0 计数。

| 主机、方向 | C# 与 CT2 单行的译文 / 长度差异句数 | C# 与 CT2 八行的译文差异句数 | 长度差异句数 | 八行减 C# 的总词元差 | 逐句长度差绝对值之和 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Windows 英中 | 25 / 14 | 25、26、26 | 13、14、13 | −11、−13、−12 | 21、23、22 |
| Windows 中英 | 19 / 13 | 19 | 13 | −4、−5、−5 | 24、25、23 |
| Linux 英中 | 24 / 12 | 24 | 12 | −8 | 22 |
| Linux 中英 | 21 / 14 | 20 | 14 | −3 | 23 |

Windows C# 源 ID 和生成 ID 取自独立的 [原版及候选单核诊断](../trace/) 和 [RunBatch 重放](../validation/)。后者按原始清单分给四次长批调用。两版单核记录按同轮排列重放，双向三轮共 600 对源 ID、生成 ID 和译文完全相同，且与长批重放一致。每份正式计时另核对状态、译文、长度和停止条件。相对八行 CT2，Windows 英中第 166 行两个结果都长 55 个词元，首次分歧在下标 30，541 变为 3517，译文中“多个目标”的位置改变。Linux C# 计时文件未导出 ID，报告将相应的词元比较标记为 unavailable。Linux 两种 CT2 配置均可逐词元核对。

**如何读速度表。** 同机、同方向、同一份 dev100 排列、同四核预算和最多八条在途句子的配置，可比较原文到完整译文的成功句/秒。按各组三轮中位数相除，C# 双行相对 CT2 八行，Windows 英中和中英分别为 1.177×、1.163×，Linux 分别为 1.132×、1.114×。四组均低于 1.2×。Linux 英中单独第 1 轮为 1.204×，同方向另两轮为 1.132×、1.054×。Linux 的 C# 批量与 CT2 批量分时采集，Windows 则在同一窗口轮转。配置选择按每台机器的调优集，独立阶段的最快一轮只用于查波动。

每轮 C# 比 CT2 八行多生成 3 至 13 个正文词元，按 CT2 总量计约 0.11% 至 0.55%。最终候选长度无法反映束搜索中被淘汰的候选、补齐或提前结束的计算量。逐步计算差异见[固定前缀](#固定前缀)。C# 四个调用方各预先持有两句，整组返回时两句共用一个延迟。CT2 八个调用方独立提交，等待凑批计入延迟。两组 P95 描述各自的闭环请求，线上逐条到达需另看 HTTP 记录。原始 CT2 与 Runner 的 P50 取最近秩，上级汇总表的 P50 取中间两项均值，P95、P99 均取向上取整的秩。

三款转换 F32 的计时对照另列同源转换信息、生成规则与 ID 验收，倍数限定在各自同精度的 dev100。对 BF16、F16、Q8_0、Q4 等布局，只有同精度、同一任务且规则对齐的独立引擎才参与 1.2× 判定。上游 PyTorch F32 单轮可供比较资源和质量。CT2 诊断核上的留出集、Beam 1、固定前缀和 HTTP 均有各自的计时范围。

## 跨平台验收

[linux_audit.py](linux_audit.py) 以模型、方向、切分、并发和轮序为键，逐条核对上级目录 linux 与 Windows 的报告。linux/partition 下的各档再按工作线程数匹配，并与 linux/light 中同一轮的标准配置对照。Linux 正式核为 CPU 0、1、2、3。Windows CT2 的单行 devtest 使用诊断核，只对照输出和质量。跨平台表中 unavailable 表示计时文件未导出该字段，missing 表示对应的另一份报告在所检查的目录中缺失。

Linux QingYi 18 组 dev100 和双向完整 devtest 中，base 与 release 的状态、译文、源长度、生成长度及停止条件完全一致。Linux devtest 每方向均成功 1,012 条。双行 RunBatch 的 2,024 条公开输出与本机 release 相同。C# 英中 BLEU / chrF 为 31.3563 / 28.5074，中英为 22.4627 / 53.8370，CT2 分别为 31.3067 / 28.4798、22.4035 / 53.8282。C# 在 Windows 和 Linux 间英中有 13 条、中英有 7 条译文不同，两个方向各有 7 条生成长度不同，原版、release 和双行重放都有相同差异。CT2 跨平台源 ID 一致，输出 ID 差 266、196 条，译文差 266、195 条。详见 [Linux 复核](audit/linux.json)。

[Linux](../linux/paired/) 与 [Windows](../paired/) 的 C# 合批在八路请求下测试 1、2、4、8 行。两个方向各三轮、每轮 100 句，每台主机 2,400 条的公开输出与本机同轮 release 一致。跨平台比较，24 组每组有 1 条输出差异。32 路双行合批另核验两台主机各 600 条，Windows 使用 [quiet 中的 double 轮次](../quiet/)，两边也都与本机 release 相同，跨平台每组差 1 条。

Marian F32、F16、Q8_0、SMALL-100、M2M100 各跑一轮单路、三轮八路和一轮 32 路。在 25 组共 2,500 条[轻量模型请求](../linux/light/)中，Linux 原版与 release 的生成 ID、译文及停止条件全同。

Linux 的 Marian F16、SMALL-100 和 M2M100 额外测试八路请求下[一个和两个工作线程](../linux/partition/)。六组各 100 条，原版与 release 的输出 ID、译文及停止条件都与各自四工作线程配置一致。PLaMo、Hy-MT3、IndexTranslate 的两会话和四会话也在同一轮各完成 100 条，共 600 条生成 ID、译文、长度和停止条件与单会话一致。CT2 F32 的[线程调优](../linux/light-tune/)覆盖 1×4、2×2、4×1，各 40 条，三款模型都选 4×1。所有候选布局的源 ID、生成 ID、译文和终止条件相同。

[QingYi 借核阈值](../linux/threshold/)从 8 Mi 次乘加降到 1 Mi 后，Linux 单路英中吞吐中位从 17.573 升到 17.912 句/秒，中英从 16.612 升到 17.162。八路英中从 42.070 降到 41.719，中英从 38.724 升到 39.198。双向、两种并发、两种阈值各三轮共 2,400 条均与对应原版的公开输出相同。复算记录在 [Linux 复核](audit/linux.json) 的 variants 字段。

| Linux 英中八路，三轮中位 | C# 原版句/秒 | C# release 句/秒 | CT2 单行句/秒 | C# release / CT2 单行 P95，毫秒 |
| --- | ---: | ---: | ---: | ---: |
| Marian F32 | 11.679 | 11.630 | 11.801 | 923.3 / 917.6 |
| SMALL-100 F32 | 2.900 | 6.827 | 2.730 | 1589.1 / 3961.6 |
| M2M100 F32 | 1.663 | 3.838 | 1.548 | 2915.1 / 6995.4 |

各模型三轮 dev100，共 900 条。CT2 单行与同平台 C# release 的生成 ID、译文、长度与停止条件一致。C# 公开计时报告缺少源 ID。CT2 导出的源 ID 按逐句摘要核验。Linux F32 单行的原始报告保留转换件摘要，早期脚本没有在各进程单独写出 CT2 动态库摘要。

Linux CT2 的[合批调优](../linux/batched/selection.json)也选中八行 1×4，双向合计 43.241 句/秒。使用同一个排队实现，dev100 三轮的英中吞吐中位由单行 4×1 的 25.963 增至 44.550 句/秒，P95 从 410.7 降至 261.1 毫秒。中英由 23.658 增至 43.421 句/秒，P95 从 446.1 降至 255.5 毫秒。单行与原 CT2 每条输出 ID 均相同。八行合批每轮各方向均有一条输出 ID 和译文差异，英中第 204 行的“降雨部分”变成“部分降雨”，中英第 540 行的 requested 变成 demanded。三轮差异均落在相同样本。详见 [Linux 合批复核](audit/linux-batched.json)。

Linux 八行 1×4 的[完整留出集](../linux/batched/devtest/)每方向均成功 1,012 条，英中 BLEU / chrF 为 31.2868 / 28.4604，中英为 22.4039 / 53.8305。相对同平台 CT2 单行，源 ID 相同，生成 ID 与译文分别差 4、1 条，两个方向各一条生成长度变化。英中第 60、225、590、856 行分别涉及数字写法、乐队名称与巡演、夫妻的单复数、路线措辞。例如第 225 行的首个词元从 263 变为 352，“艾罗·史密斯”变为 Aerosmith。中英第 40 行首个词元从 812 变为 1061，On the journey 改为 During the journey。

Linux 八行对 Linux C# release 的译文差异数为英中 274、中英 213。与 Windows 八行四线程比较，每方向 127 次调用的批内成员一致，源 ID 相同，生成 ID 差 250、188 条，译文差 247、187 条，生成长度差 147、116 条。两次测量的 CPU、操作系统和 CT2 原生库均有差别，无法单独归因于其中一项。

按每句的 generated 字段复算，完整留出集的总长度差与 dev100 有所不同。Windows 英中 1,012 句的总长度只差一个词元，其中 165 句的长度改变。下表最后两列按 C# 双行与 CT2 八行的同一 ID 逐句比较。每组均完成全部请求。

| 主机、方向 | C# 双行正文词元 | CT2 单行 | CT2 八行 | 长度变化句数 | 逐句长度差绝对值之和 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Windows 英中 | 23539 | 23555 | 23538 | 165 | 269 |
| Windows 中英 | 28905 | 28908 | 28918 | 120 | 215 |
| Linux 英中 | 23546 | 23561 | 23562 | 160 | 268 |
| Linux 中英 | 28900 | 28961 | 28962 | 134 | 226 |

## 固定前缀

[prefix/check.py](prefix/check.py) 在两个方向的五档调优集中各取第一个样本，固定 CPU 12–15。由 CT2 无惩罚贪心生成前 8 步，使用同一目标前缀重新执行，验证自由与强制路径的 48,000 维原始 logits 逐位相同且每步最大值为正。C# 独立诊断项目在两个源码树分别编译，直接调用 Weights、Tokenizer、Transformer.Encode 和 Step，给每步喂同一前缀，比较归一化编码器输出、逐层 cross KV、逐步 self KV 的 SHA-256 和完整 logits 二进制。原始浮点文件在 G:\mt-lab\ref\prefix，可由脚本重建。

在 [v5 比较](prefix/comparison.v5.json) 中，10 个样本所有 C# 缓存和编码结果相同，80 步共 3,840,000 个 logits 逐字节相同。对 CT2 最大绝对误差 0.339455，平均绝对误差 0.039717，Top-1 一致 78/80。首次分歧为英中第一档第 5 步，C# 的词元 237 和 16810 得分 5.979706、5.937911，CT2 对应为 5.994974、6.055491。另一次发生在第三档第 8 步。该检查只隔离同前缀数值差异。CT2 Python 译码接口能取回原始 logits，内部编码张量和缓存哈希仅在两个 C# 构建之间核对。

## 其他模型的独立执行

原始权重、版本、校验摘要和逐句输入输出记录在 [upstream](upstream)。PyTorch 2.15.0+cpu，CPU eager、F32、贪心、最大 160，关闭网络加载。每个模型单独进程，先做独立预热。Marian 使用完整英中业务 20 条，其余五个模型各做双向业务两条，固定为 business.12 与 business.15。原始模型生成验证针对加载、语言方向与终止，12–15 的诊断耗时只作排查。

| 模型与上游 | Transformers | 对齐方式 |
| --- | --- | --- |
| [Marian](https://huggingface.co/Helsinki-NLP/opus-mt-en-zh/tree/408d9bc410a388e1d9aef112a2daba955b945255) | 4.49.0 | 前缀 >>cmn_Hans<<，禁用 65000，强制末位 EOS 0 |
| [SMALL-100](https://huggingface.co/alirezamsh/small100/tree/8ab680e26a596d2e3d2d2d17ae0f68df1037328c) | 4.49.0 | 使用发布者 SMALL100Tokenizer，输入首项为目标语言，译码从 2 开始 |
| [M2M100](https://huggingface.co/facebook/m2m100_418M/tree/55c2e61bbf05dfb8d7abccdc3fae6fc8512fd636) | 4.49.0 | 输入首项为源语言，目标首词元强制为目标语言 ID |
| [PLaMo](https://huggingface.co/pfnet/plamo-3-translate-0.8b/tree/81cf269eda669a128657aae7337fe6518eda772a) | 4.57.1 | 发布者 Python 模型及 PFML3 模板，中文用 zh-hans |
| [Hy-MT3](https://huggingface.co/tencent/Hy-MT3-1.8B/tree/3e6f986e50bc409f31168973183bf653b236174d) | 5.6.0 | 与 C# 相同的英文翻译指令和 1.05 重复惩罚，关闭模型卡的采样 |
| [Index-Translate](https://huggingface.co/IndexTeam/Index-Translate-2B/tree/9bc08445315723eb9b77d1b93505915eb03c3f01) | 5.6.0 | 官方 trans_prompt 和聊天模板，enable_thinking=False，使用 Qwen3_5ForConditionalGeneration |

PLaMo、Hy-MT3、Index 的上游实现读取 BF16 发行权重后展开到 F32 计算。三款模型的[原生 C# 业务重放](../decoder/results/business-data/)与上游各核对英中和中英两条，共 12 条。完整提示 ID、含 EOS 的生成 ID、译文和自然终止状态逐项一致。上游与原生的精度和核数差异见[解码器报告](../decoder/README.md)。M2M100 在 business.12 英中把 4.2 公里译成 4 公里，HF 和独立 CT2 均有该问题。

Marian、SMALL-100、M2M100 另用 [CTranslate2 转换器](https://opennmt.net/CTranslate2/guides/transformers.html) 从同一发布源生成 F32，版本 4.9.3，转换使用 Transformers 4.57.1；4.49.0 的 from_pretrained 拒绝转换器传入的 dtype 参数。转换产物在 G:\mt-lab\ref\converted，逐文件摘要见 [conversion](conversion)。Marian 转换以全零初始嵌入代替 65000 起始 PAD，投影去掉该禁用行。SMALL-100 与 M2M100 分别按目标标签和源标签处理，后者显式传目标前缀。两端都记录含 EOS 的完整生成 ID。与原始 Transformers 的 [28 条交叉检查](audit/converted-smoke.json) 全部输入、输出 ID、译文和停止一致。正式英中 dev100 每项独立请求，4 个单线程执行实例、8 路 FIFO，逐条核对原始输入 ID 的哈希。各配置的吞吐、轮数和资源数据见 [performance.json](audit/performance.json)，评分见 audit/converted.*.json。F16、Q8_0、混合 GGUF 各自的吞吐需单独报告。

原始发布权重和 CT2 的 28 条业务样本也逐 ID 对照了 C# base、check 两个构建。三款模型的输入长度、输出 ID、译文、生成长度及停止条件均相同。C# 计时报告省略源 ID，因此审计中的 unavailable_sourceIds 表示该字段缺失。另用 [编码器分词诊断](../encoder/source-ids.json) 对 dev100 逐模型核对源 ID。每个模型 100 组与 CT2 相同。

| CT2 F32 英中 | 吞吐中位及范围，句/秒 | P50 / P95 / P99，毫秒 | 每请求 CPU 毫秒 | 峰值工作集最大值，MiB | BLEU / chrF |
| --- | ---: | ---: | ---: | ---: | ---: |
| Marian | 8.366（7.824–11.021） | 934.1 / 1238.9 / 1490.4 | 463.4 | 549.6 | 30.1375 / 28.1377 |
| SMALL-100 | 2.539（2.026–2.653） | 3042.6 / 4689.7 / 5017.4 | 1539.2 | 2178.9 | 26.0513 / 25.0661 |
| M2M100 | 1.054（1.026–1.255） | 7210.6 / 10586.4 / 10957.7 | 3486.7 | 3380.2 | 25.6683 / 24.0224 |

每款模型共 3 轮，每轮 100 条，9 轮均全部完成，跨轮核对每条输入 ID、生成 ID、停止条件及译文一致。上表的延迟和每请求 CPU 时间均为三轮中位数。这组独立参考在正式轮转前测量，耗时受到其他核负载波动的影响。这里的 BLEU 与 chrF 取自 dev100 速度集。

在上级目录的 [light_series.py](../light_series.py) 轮转前，使用独立 tune40 英中样本比较 CT2 F32 布局。每个配置一个进程，预热 10 条后以 8 路 FIFO 完整翻译 40 条，各模型依次轮换起始配置。表格每格为句/秒和整句 P95 毫秒。

| 模型 | 1×4 | 2×2 | 4×1 |
| --- | ---: | ---: | ---: |
| Marian | 5.938 / 1630.8 | 5.852 / 1690.2 | 6.454 / 1717.1 |
| SMALL-100 | 1.768 / 5676.3 | 1.481 / 6175.4 | 2.046 / 5160.7 |
| M2M100 | 0.965 / 10290.2 | 1.020 / 9940.4 | 1.064 / 9770.3 |

共 360 次请求全部完成。同一模型跨布局的输入 ID、生成 ID、译文与停止条件逐项一致。每个模型按有效吞吐最高选取，平局时依次比较 P95 和每请求 CPU 时间。三者都选 [4×1](formal/converted-choices.json)。Marian 4×1 相比 1×4 的 P95 多 86.3 毫秒，平均每请求 CPU 减少 74.6 毫秒。原始结果在 [converted-tune](formal/converted-tune/)，摘要见 [converted-tuning.json](audit/converted-tuning.json)。最终轮转结果写入上级目录 light-final，复核时再与独立参考逐项核对。

Marian 的 [英中 dev100 对照](audit/converted.marian.json) 采用各自的默认贪心生成。C# Runner 的通用参数 beam 仅传给 QingYi。C# F32 的 base、opt 和 check 均与 CT2 F32 的 100 条译文、生成 ID、输入长度和停止条件一致。C# check 首轮吞吐 8.069 句/秒、P95 为 1,394.7 毫秒，CT2 同一轮为 11.021 句/秒、1,083.7 毫秒。该比较只覆盖一个相同排列，CT2 三轮吞吐变化较大。

CT2 F32、C# F16、C# Q8_0 的 BLEU / chrF 分别为 30.1375 / 28.1377、30.1402 / 28.1348、30.0154 / 28.0836。与 CT2 F32 比较，C# F16 只有第 6 行出现差异，在位置 16 继续生成“来的”，CT2 已生成 EOS。Q8_0 有 23 条不同，例如第 373 行末尾省去了“有毒的叶子或水果”。这两种布局的原版与优化版各自有相同的差异。

## 三款 F32 模型的原生多行调用

[converted_batch.py](converted_batch.py) 复用 QingYi 的八路闭环队列，使用相同的 CT2 F32 转换件、语言标记、EOS 规则、贪心解码和生成上限。每批使用一次 translate_batch。M2M100 为批内每行分别传入目标前缀。四行批次最多能同时执行两批，故比较两个双线程实例和一个四线程实例。八行批次同时只会有一批在途，使用一个四线程实例。

每档分别在独占窗口中启动新进程，预热 10 条后翻译 40 条调优句。按完整成功吞吐最高、并列时整句 P95 最低，逐模型选择[配置](converted-batched/selection.json)。正式测速使用相同的三种 dev100 排列。每轮记录每批成员、分词与生成时间、源 ID 和生成 ID。评分脚本按样本 ID 对照同模型、同排列的单行、合批和原生 C# release，汇总见[合批审计](converted-batched/audit.json)。

Windows 九组调优共完成 360 条，所有生成 ID、译文、状态均与同模型的单行 4×1 一致。表中每格为成功句/秒和整句 P95 毫秒。

| 英中 tune40 | 四行 2×2 | 四行 1×4 | 八行 1×4 |
| --- | ---: | ---: | ---: |
| Marian | 17.560 / 776.3 | 15.906 / 622.3 | 23.741 / 440.0 |
| SMALL-100 | 4.346 / 3349.8 | 5.132 / 1923.4 | 7.320 / 1379.3 |
| M2M100-418M | 2.013 / 6785.5 | 1.987 / 5475.6 | 3.951 / 2610.0 |

正式 dev100 三款都选八行 1×4。每款三轮的 300 句均成功，所有源 ID、生成 ID、长度、译文和终止条件都与各自同轮的单行 CT2 相同。与 C# release 的 900 组生成 ID、译文、长度和终止也逐项相同。CT2 单行和 C# 的[轮转结果](audit/light-final.json)在相同四核与相同语料排列下测得，八行 CT2 在另一个时段运行。表内为三轮中位，括号给出最低和最高吞吐。

| Windows 英中 dev100 | 原版 C# 句/秒 | release 句/秒 | CT2 单行句/秒 | CT2 八行句/秒 | 八行 P95，毫秒 | 八行 CPU 毫秒/句 | release / CT2 八行 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Marian F32 | 9.037 | 8.750 | 9.496 | 24.427（23.079–26.792） | 425.5 | 161.7 | 0.36× |
| SMALL-100 F32 | 2.693 | 4.276 | 2.970 | 7.732（7.275–8.376） | 1316.9 | 510.9 | 0.55× |
| M2M100-418M F32 | 1.453 | 2.273 | 1.472 | 4.004（3.895–4.332） | 2622.9 | 985.0 | 0.57× |

Linux 的[九组调优](../linux/converted-batched/selection.json)也都选中八行 1×4。调优 360 条和三轮 dev100 共 900 条的源 ID、生成 ID、长度、译文与停止状态均与本机同一轮的单行记录一致。dev100 的全部 900 条生成 ID、长度、译文及终止也与本机 C# release 一致。下表列出各自三轮中位数，见 [Linux 合批复核](audit/linux-converted-batched.json)。

| Linux 英中 dev100 | CT2 八行句/秒 | 整句 P95，毫秒 | 每请求 CPU 毫秒 | C# release 句/秒 | C# / CT2 八行 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Marian F32 | 22.700 | 445.8 | 175.8 | 11.630 | 0.51× |
| SMALL-100 F32 | 5.212 | 1779.2 | 766.7 | 6.827 | 1.31× |
| M2M100-418M F32 | 3.371 | 2678.7 | 1185.1 | 3.838 | 1.14× |

### Marian F32 的八会话词表投影

后续增加了 [BatchedAdapter](../encoder/VOCABULARY.md)。同一套四核上开八个独立会话，在词表投影阶段合并可用行。下面以同为八会话的原版为分母。CT2 仍取各自平台调优选出的八行 1×4。八会话与 CT2 的测量时间段不同。每个配置各三轮 dev100，八会话原版和候选的全部 1,200 条生成 ID、译文、源长度、生成长度、停止状态均与对应轮次 CT2 一致。

| 主机 | 原版句/秒 | BatchedAdapter 句/秒及范围 | 原版 / 候选 P95，毫秒 | 候选 / 原版 | 候选 / CT2 八行 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Windows](../marian-batched/) | 13.058 | 16.305（13.021–16.399） | 1051.1 / 828.5 | 1.249× | 0.667× |
| [Linux](../linux/marian-batched/) | 9.822 | 13.076（12.967–13.249） | 1378.2 / 1034.4 | 1.331× | 0.576× |

Windows 第 2 轮原版 13.105、候选 13.021 句/秒，当轮吞吐略降。Linux 单路和 32 路各追加一轮，均完成 100 条，吞吐为 6.506、13.198 句/秒，P95 为 268.6、2799.0 毫秒。八会话留出集同样完成 1,012 条，与 CT2 的生成 ID、译文、长度及停止状态相同。计时中的源 ID 留空，分词复查见[词表投影验收](../encoder/VOCABULARY.md)。

### F32 的英中留出集

[质量重放](converted_acceptance.py) 采用 8 个闭环客户、每次 8 行和一个双线程 CT2 实例。Marian、SMALL-100 固定逻辑 CPU 16、17，M2M100-418M 固定 8、10。每次预热 10 句，按种子 20261223 的第 0 轮顺序处理 1,012 句，共 126 个八行批次和一个四行尾批。再用相同布局重放 dev100，比对正式四核报告。吞吐和延迟的对外比较使用四核 dev100。

[验收脚本](acceptance_audit.py) 从[发布者分词器](lengths/devtest/)和 [C# 原版、优化版的源 ID 重放](../encoder/source-ids.json) 校验每个样本的语言标签、完整源词元和 EOS，再比较生成 ID、译文、长度和终止状态。两版 C# 的 3,036 组输入各自都与发布者逐项相同。审计保留首个不同的输出位置、两侧词元 ID 和译文。达到 160 个生成词元的请求计入失败，严格评分时保留对应参考译文并将假设译文置空。

Marian F32 的[英中验收](audit/converted.devtest.marian.json)完成 1,012 句，CT2 与两版 C# 所有源 ID、生成 ID、译文、长度和终止状态一致。三者 BLEU 均为 31.8410，chrF 均为 28.5482。

SMALL-100 的[英中验收](audit/converted.devtest.small100.json)成功 1,011 句，三者 BLEU 均为 27.1386，chrF 均为 25.0263。第 465 行反复生成“古代”，三者的前 159 个词元相同。第 160 个词元 C# 强制写入 EOS 2，CT2 生成 14480。其余译文、输入和输出 ID、长度及停止条件均相同。

M2M100-418M 的[英中验收](audit/converted.devtest.m2m100.json)成功 1,009 句，三者 BLEU 均为 27.1931，chrF 均为 25.0829。成功项的源 ID、生成 ID、译文、长度和停止条件完全相同。第 4、273、361 行均重复到上限。三个实现的前 159 个生成词元分别相同。最后一位 C# 强制写入 EOS 2，CT2 继续生成 8866、17017、2564，故三条失败样本的原始译文不同。

三款模型各自的双线程 dev100 与四核正式第 0 轮在 13 次调用里每批成员一致。合计 300 条输入 ID、输出 ID、译文和终止条件与四核正式单行、合批均一致。每款模型的审计文件中，devCrosscheck 分别记录单行对照和八行对照。

## 中译英完整留出集

[五款输入摘要](lengths/devtest/)用文件名后缀 zh-en.jsonl 标明方向。每款按 [FLORES-200 中英清单](data/devtest.zh-en.jsonl) 顺序计算 1,012 个输入。raw 为原文单独分词的长度，input 为送入模型的完整长度，inputIdsSha256 为完整词元逐个编码成小端 Int32 后的 SHA-256。CT2 报告用 [acceptance_audit.py](acceptance_audit.py) 核对源 ID、输出 ID、文本、长度和停止条件，三个解码器用 [reverse_audit.py](reverse_audit.py) 核对实际提示 ID、原文长度、洗牌后的输入文件摘要、分批、结束标记和严格评分。英语目标使用 SacreBLEU 2.5.1 的 13a 分词和 chrF，达到上限的请求保留原始输出，计分时用空译文。

| 模型 | 原文词元范围 | 模板或方向标签后 | 生成约束 |
| --- | ---: | ---: | --- |
| SMALL-100 | 11–88 | 13–90 | 输入先放目标英语标签，末尾 EOS |
| M2M100-418M | 11–88 | 13–90 | 输入先放中文标签，首个生成词元强制为英语标签 |
| PLaMo | 10–102 | 31–123 | 完整发布者模板，源语言 zh-hans |
| Hy-MT3 | 7–75 | 31–99 | 发布者对话模板 |
| IndexTranslate | 7–76 | 38–107 | 发布者客户端模板 |

两款多语模型在 Windows 的原版和候选分词器共重放 4,048 组输入，全部匹配发布者摘要。CT2 F32 复用英中转换件，按实际方向切换语言标记。先核对每款 dev100，200 句均完成，生成 ID、译文、长度和停止条件与 C# check 完全相同。中英留出集只比较质量。CT2 运行在 Windows 的 16、17 或 8、10 核，SMALL-100 的 C# 运行在 Windows，418M 的 C# 运行在 Linux。Linux Runner 的输入 ID 未导出，另存的 Windows 分词重放可核对两套分词器。

| 模型 | C# 运行环境 | 成功数 / 1,012 | BLEU | chrF | 自然结束词元 |
| --- | --- | ---: | ---: | ---: | ---: |
| [SMALL-100](audit/converted.devtest.small100.zh-en.json) | Windows CPU 12–15 | 1,011 | 19.9756 | 50.0433 | 2 |
| [M2M100-418M](audit/converted.devtest.m2m100.zh-en.json) | Linux CPU 4–7 | 1,011 | 19.1812 | 49.9095 | 2 |
| [PLaMo](audit/reverse.devtest.plamo.json) | Windows CPU 8、10 | 1,012 | 29.4180 | 58.7273 | 16 |
| [Hy-MT3](audit/reverse.devtest.hunyuan.json) | Linux CPU 0–3 | 1,012 | 26.3642 | 58.1723 | 120020 |
| [IndexTranslate](audit/reverse.devtest.index.json) | Linux CPU 0–3 | 1,012 | 27.6059 | 58.5829 | 248046 |

SMALL-100 和 M2M100-418M 的 C# 原版与候选逐条比较，每款的 1,012 条生成 ID、译文、生成长度及停止状态均相同。SMALL-100 第 83 行重复 “Army's”，418M 第 341 行重复 “brave”，均达到 160 个生成词元的上限。

在各自的 127 次 CT2 调用中，SMALL-100 总计生成 33,059 个词元，418M 生成 34,683 个，均与 C# 相同。418M 的每句生成均以目标语言标签 128022 开头。两款各有 1,011 条成功译文和生成 ID 全部一致，严格评分也相同。两条失败项的前 159 个词元各自一致，末位 C# 强制写入 EOS 2，CT2 在 SMALL-100 上生成 6295、在 418M 上生成 470。

PLaMo、Hy-MT3 和 IndexTranslate 各完成 338 批，3,036 条完整输入的词元 ID 均与发布者一致，全部自然结束。

IndexTranslate 的[发布者客户端](https://github.com/bilibili/Index-Translate/blob/8af349574b96a14f998b076e8df2f2028eb13f91/inference/llm/translate.py#L273)在填入提示前调用 `text.strip()`。[C# 提示构造](../../../src/Maomi.LLM.Runtime.Translation.IndexTranslate/IndexTranslatePrompt.cs)同样裁剪两端空白，`sourceTokens` 统计裁剪后的原文。第 74、137、750 行各有一个尾空格。用发布者的 tokenizer.json 重放，原文为 40、20、31 个词元，裁掉尾部的 220 后分别为 39、19、30 个。三句在完整提示内都从下标 22 开始，完整提示分别为 70、50、61 个词元。原始与裁剪后的词元及分词器 SHA-256 见审计中的 `indexSourceLengths`，[C# 分词重放](../decoder/results/prompt-ids.json)另核对裁剪前的原文长度。

## AMD Linux 上的上游解码器

[hf_linux.py](hf_linux.py) 使用与 Windows 业务样本相同的发布者仓库、修订、模型摘要、提示词和贪心参数。运行在 Python 3.12.3、PyTorch 2.15.0+cpu、四核 CPU 0–3，算子线程 4，算子间线程 1。PLaMo 单独使用 Transformers 4.57.1，其余两款使用 5.6.0。上游检查点载入 F32，C# 直接映射 BF16 权重。两者逐项对照质量和资源，精度与数值实现有差异。

每款先在原始 business.12、business.15 上做逐行生成，再把同一对样本合成一批。小样在 CPU 独占窗口中执行，逐行和合批的完整提示 ID、生成 ID、译文、终止状态全部相同才进入 dev100。正式进程重新加载，只使用另外 10 条预热句。8 个闭环客户端每批调用一次 generate，批内左填充并显式传 attention_mask。输出从填充后提示宽度开始截取，保留首个 EOS，核对 EOS 之后只有填充项。每句计入原文分词、动态模板、排队、生成和反分词，实际合并 12 个八行批次和一个四行尾批。逐请求和原始词元见 [hf-results](hf-results/)，[复核脚本](hf_linux_audit.py)另与 Windows 上游及本机 C# 的单行原版、单行优化版和三行合批逐句比较。

六条业务样本的 Windows 与 Linux 上游单行生成、Linux 双行生成完全相同。三款各自完整翻译第 0 轮 dev100 的全部 100 句。共 300 句的提示 ID、生成 ID、译文、长度和停止状态与 Linux C# 三行合批逐项一致。两款单行 C# 构建的输出也一致，单行 Runner 只记录输入长度。下表是同一轮的实测，BLEU 和 chrF 取自 dev100。峰值列为进程内存，计入模型、解释器或 .NET 运行时、分词器和工作区。

| AMD 英中 dev100 | 上游 F32 句/秒 | C# BF16 句/秒 | 上游 / C# P95，毫秒 | 上游 / C# 峰值，GiB | BLEU / chrF |
| --- | ---: | ---: | ---: | ---: | ---: |
| [PLaMo](audit/hf-linux.plamo.json) | 0.5910 | 1.5700 | 18991.2 / 6627.6 | 5.49 / 1.66 | 42.3999 / 36.0245 |
| [Hy-MT3](audit/hf-linux.hunyuan.json) | 0.3497 | 0.9018 | 30859.3 / 11201.0 | 10.46 / 3.55 | 49.3779 / 41.7239 |
| [IndexTranslate](audit/hf-linux.index.json) | 0.2898 | 0.7665 | 36464.0 / 13360.5 | 12.87 / 4.16 | 42.0269 / 35.6752 |

上游按完整请求计算，每句平均占用 CPU 4712.8、10616.1、12500.7 毫秒。以上只比较第 0 轮同排列的实际资源消耗。Python 使用 F32 eager 和八行静态批次，C# 使用 BF16 映射和最多三行合批，因此这些差距同时包含权重精度、内核、批次和调度影响。

在有网络的准备机上运行以下第一条命令，将哈希验证后的 hf/wheels 目录复制到 Linux 实验目录。所用的 [47 个 CPython 3.12 x86-64 发行包](hf-linux-wheels.json)共 340,718,978 字节。其余文件为本目录的 hf_setup.py、hf-linux-wheels.json、hf_cpu.py、hf_linux.py、batch_ct2.py、ct2.py 和 corpus.py，均放在实验目录下的 hf 中。hf/index-client-source-v1/translate.py 使用上表 Index 发布者提示客户端，脚本固定验证 SHA-256。data 放英中 business、warmup、dev 清单。models 放三个完整发布目录及 translation-community-20261209.lock.json，PLaMo 还需锁文件中记录的 modeling_plamo.py 和 tokenization_plamo.py。

~~~bash
python3.12 -B hf_setup.py ./staging --fetch-only
# Linux 实验目录
python3.12 -I -S -B hf/hf_setup.py "$PWD"
for split in business dev
do
  for family in plamo hunyuan index
  do
    python3.12 -I -S -B hf/hf_linux.py "$PWD" "$family" --split "$split"
  done
done
~~~

把远端 hf-results 复制到本目录后，在评分环境执行 python -B hf_linux_audit.py。Linux 解压和运行都使用同一个实验目录的 formal.lock。-S 隔离系统站点包，本次主机的系统 Pillow 缺少当前 Python 对应的 _imaging 扩展，PLaMo 在导入阶段首次失败后以此参数重跑。

## 复现

以下命令从本目录执行。Windows 上使用独立 Python 3.12 环境，CPU 亲和性按主机拓扑调整。原始资产目录和已冻结的 PyTorch / Transformers 环境来自 F:\workspace\maomi_llm\artifacts，发布者模型来自 G:\models\maomi-bench。可通过各脚本的参数调整。脚本仅加载本地模型。训练集与译文均未加入运行时缓存。

~~~powershell
uv venv --python 3.12 G:/mt-lab/ref/venv
uv pip install --python G:/mt-lab/ref/venv/Scripts/python.exe ctranslate2==4.9.3 sentencepiece==0.2.0 'sacrebleu[ja]==2.5.1' psutil==7.2.2 numpy==2.5.5
$py = 'G:/mt-lab/ref/venv/Scripts/python.exe'
& $py -B corpus.py
& $py -B cases.py
& $py -B lengths.py
& $py -B lengths.py --acceptance
& $py -B lengths.py --acceptance --direction zh-en
& $py -B sweep.py
& $py -B ct2.py --out formal/fifo --cpus 0,2,4,6 --fifo --lock G:/mt-lab/formal.lock --split dev --clients 8 32 --rounds 0 1 2
& $py -B ct2.py --out acceptance --split devtest --beam 2
& $py -B ct2.py --out acceptance --split devtest --beam 1 --fifo
& $py -B ct2.py --out acceptance --split business --fifo
& $py -B prefix/check.py --label v5
& $py -B replay.py --versions base v4 v5 --verify-saved
& $py -B hf_cpu.py marian --limit 20
& $py -B probe_all.py small100 m2m100 plamo hunyuan index
& $py -B convert.py marian small100 m2m100
& $py -B converted_cpu.py marian --warm 2
& $py -B converted_series.py small100 m2m100 --warm 1 --limit 2
& $py -B converted_series.py marian small100 m2m100 --out formal/converted --formal --split dev --pairs en-zh --rounds 0 1 2
& $py -B converted_tune.py
& $py -B converted_batch.py
& $py -B batch_audit.py --converted
& $py -B converted_acceptance.py
& $py -B acceptance_audit.py --work G:/mt-lab/encoder
& $py -B converted_acceptance.py --direction zh-en
& $py -B acceptance_audit.py --direction zh-en --work G:/mt-lab/encoder
& $py -B reverse_audit.py
& $py -B batch_ct2.py
& $py -B batch_ct2.py --cpus 16,17 --config 8 1 2 --split dev --cycle 0 --out batched/diagnostic
& $py -B batch_ct2.py --cpus 16,17 --config 8 1 2 --split devtest --cycle 0
@'
from pathlib import Path
import subprocess
import sys
from ct2 import exclusive
with exclusive(Path("G:/mt-lab/formal.lock")):
    subprocess.run([sys.executable, "-B", "batch_ct2.py", "--config", "8", "1", "4",
                    "--split", "devtest", "--cycle", "0"], check=True)
'@ | & $py -B -
& $py -B batch_audit.py
& $py -B quiet_series.py --out ../quiet --builds base release pair double single batch
& $py -B dev_generation.py
& $py -B linux_audit.py
& $py -B batch_audit.py --linux
& $py -B batch_audit.py --linux --converted
& $py -B summarize.py
& $py -B score.py data/dev.en-zh.jsonl ../trace/en-zh.base.json ../trace/en-zh.v4.json formal/fifo/ct2.dev.en-zh.b2.w4x1.c8.r0.json --round 0 --out audit/trace.en-zh.json
~~~

[replay.py](replay.py) 使用 ../profile.py 生成的独立诊断构建。它将完整 devtest 切成四组，绑定 12、13、14、15 各一进程重放，再以 ID 核对独立计时文件的译文、源长度、生成长度和终止条件，确认一致后补充词元序列。计时一律读取原始正式报告。校验结果保留诊断 DLL 和原报告的 SHA-256。

运行 acceptance_audit.py 前，按照[编码器复现步骤](../encoder/README.md)生成 source-base、source-check 和 encoder/quality 下的结果。--work 指向两个源 ID 目录所在的工作目录。脚本按已记录的 SHA-256 验证原始词元文件。

reverse_audit.py 使用冻结的 modern-runtime 中的 tokenizers 0.22.2 复核 Index 的首尾空白。也可在评分环境中安装同版 tokenizers，并通过 `--index-tokenizer` 指向发布者的 tokenizer.json。
