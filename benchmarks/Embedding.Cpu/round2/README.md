# 第二轮嵌入 CPU 优化

2026-12-26，Windows x64，Intel Core i5-13600KF。起点为已合并的 `0cd05ad3a4294ad05fe50f248d67fe7ebabb806d`（R1）。此次对照前后均开启快速路径，避免把第一轮从默认版到 FP32 的收益再算一次。沿用[第一轮的事前预算](../PLAN.md)、[模型与输入规则](../MODELS.md)和[语料、版本、参考配置](../README.md)。主要看单用户、八用户、32 段、千段以及升级时的检索质量。

## 结果如何使用

[完整实测表](RESULTS.md)按模型列出所有主档。以下结论限于本机和已测试的输入。

- 公开 C# 单会话的多语 E5 查询 P50 从 4.58 降至 3.92 ms，P95 从 6.60 降至 5.21 ms。四会话八路在途吞吐从 376 到 426 条/秒。MiniLM 从 1,027 到 1,041 条/秒。两者相对本轮并发 ORT 的中位数优势只有 1.2% 和 0.4%，单轮范围重叠。
- 12 个模型中，查询和 32 段建库吞吐分别有 11 个中位数达到最快参考。GTE 的两项分别约为 ORT 的 98.3% 和 97.5%。这里比较同权重、同样本的实测配置。六个可导出模型重跑了四个并行请求的 ORT，其余 Python 成绩来自第一轮，未能证明领先所有 CPU 框架。
- MPNet 编码 32 段从 3.57 秒到 2.33 秒，吞吐为原来的 1.53 倍。KaLM 从 18.67 秒到 13.44 秒，Qwen3 从 21.59 秒到 15.68 秒。两款 JevEmbed 超过上一轮同样本的 PyTorch CPU 参考，仍超出 10 秒目标。它们的短问吞吐低约 0.5% 至 0.6%，本轮短问题向量逐位相同。
- [两代历史索引](indexes.csv)分别以第一轮改动前的普通实现和第一轮快速实现为对照。两代各做 14 个 MLQA 检索方向及 15 种权重配置的帮助中心回放，均做旧旧、新旧、旧新、新新、新查混合库五种组合。首位无变化，Top10 或帮助集 Top3 集合完全重合。升级时仍要核对模型和分词摘要、角色、切分、维度及距离度量，再回放生产近似索引和分差小的候选。模型、模板、精度或切分有变动时单独建库，保留旧库支持回滚。

## 服务容量怎么选

在复测的 8 路 HTTP 请求下，中文 BGE、MiniLM、英文 BGE、多语 E5 分别完成 513、930、418、405 条/秒。相对于本机 ONNX Runtime 服务，吞吐中位数分别为 1.250、1.220、1.226、1.035 倍。P95 分别为 21.6、11.5、25.5、24.3 ms。多语 E5 与 ORT 的 P95 差不到 0.4 ms。初测的英文 BGE 和多语 E5 没有同时改善两项指标。以下是配置建议。

- 短问为主时，先用 4 个执行名额、每批上限 8、动态分批开启。相同 R2 构建下，中文 BGE 在 32 路时每批平均从 4.17 条缩为 3.03 条，P95 从 70.91 降到 60.30 ms。MiniLM 和英文 BGE 在 32 路时吞吐分别下降 1.7% 和 2.7%，可以对照关闭分批限制的结果。多语 E5 没有批量入口，8 路增到 32 路只从 405 增至 407 条/秒，P95 从 24.3 增至 85.4 ms。
- 四款共同加载，按原顺序把 100 问轮流分给四款模型，各三轮八路在途，R1 与 R2 分别为 457、497 条/秒，P95 为 29.2、23.5 ms。R2 的采样峰值为 784 MiB，不能用单模型热态内存直接估算混合实例上限。
- 实时短问与建库共用端点时，混合吞吐虽比 R1 高，MiniLM、英文 BGE、多语 E5 的短问 P95 从 17.9、52.0、54.8 增至 20.0、60.1、57.3 ms。若要求稳定低延迟，给离线写入单独限流，或用独立进程划分 CPU 和队列额度。中文 BGE 与 MiniLM 各 1,000 段中位为 10.19 和 8.49 秒，两组各三轮向量与 R1 逐位一致。两次千段测试分阶段进行，吞吐差异也受到机器负载影响。

12 款模型的 8 路主档共 3,600 条全部成功。中文 BGE 和 MiniLM 又按每秒 300 和 600 条持续 60 秒，合计 54,000 条。全部请求在计划到达后 500 ms 内返回，计划起点 P95 分别为 27.5、25.0 ms。两组结束时等待、执行中和活跃计算数均为零。这里轮换同一批问题，只验证一分钟的持续服务，不代表长期稳定性或最大容量。刻意制造过载的测试仍会按设计返回 429 或 504，恢复为单路后四组各 100 条全部成功。

## 质量和回退

[49,501 组逐向量对照](numeric.csv)含新旧版、同源 ORT、PyTorch、显式批量、长度边界和 1,000 段建库。最坏绝对差为 8.913e−7，最小余弦为 0.99999999997770。两代旧索引分别对照，不将重复对照视为独立样本。额外用 MiniLM 重放 [NFCorpus 分级子集](../graded/README.md)。[1,100 个向量的字节摘要](graded.json)与 R1 完全一致，仍适用[第一轮的分级指标](../graded/summary.csv)。这并未重复压测下游 BM25 或近似检索。

[项目回归日志](regression.txt)包含契约 8 项、共享数学、BERT 及 MiniLM 的默认和快速适配器、禁用 FMA 与严格累加、5 款 Encoders 真实参考与生命周期、Web 批次和代次隔离。注意力的 264 组数值和分配检查在关闭分层编译后另起 12 个进程，全部通过。打包和测试范围见[平台记录](platform.md)。未重跑与嵌入无关的视频或图像项目。

## 计算与内存取舍

1. [投影消融](packed.md)比较六种 FP32 尾行处理方式。保留 6 行主循环，复用相邻面板的广播，4、5 行不再拆成两次读取。每个输出仍按原顺序累加，按行数和不规则输出步幅逐位检查。微内核速度不能直接当作整模型吞吐。
2. Encoders 的全局注意力从 8 词元起重排 K/V，偏置按向量加。MPNet 的 32 个桶展开成按头共享的 12×767 个 float。先缩放再加相对偏置。最后不足 16 个键时遮掉无效列。Granite 的局部窗口和末层 CLS 保持原逻辑。[MPNet 专项](../../../tests/Maomi.LLM.Embedding.Cpu.Tests/MpNetChecks.cs)覆盖 7/8/9、15/16/17、31/32/33、383/384，独立双精度参考校验每个分量，串行和调度输出逐位相同。
3. 768 维模型新增下投影面板。每份额外 12 × 768 × 3072 × 4 字节，即 108 MiB。MPNet 和 Nomic 的面板总量各 324 MiB，Nomic 独立门控权重维持映射。[常量核算](panels.json)在 384 MiB 既有额度内扣除面板、数组头、偏置、构造分配与 tokenizer JSON 后仍余 55.9 和 57.2 MiB。这项估计不代表进程 RSS 上限。
4. [JevEmbed](jev.md)显式开启 FP32 且有 AVX2/FMA 时从 32 词元起复用分组键值，Qwen3 的两次乘法均跳过不可见的后缀。KaLM 保留完整双向注意力。未新增投影权重副本或会话工作区。
5. [Web](web.md)在有空位时减少排队跳转，按实例和输入类型归还会话。多工作者按等待数限制单批大小。关闭 `MAOMI_EMBEDDING_BALANCE` 只切换收集策略。单条 HTTP 协议、角色和向量维度均不变。

### 是否值得多用 108 MiB

[独立消融](ab.py)仅改变 768 维下投影。相同三轮各取 100 问、16 段。每列为整轮吞吐中位数。开发记录用 `-down` 标记，和正式 32 段分开。MPNet 倾向于长文和常驻模型，频繁卸载的短问服务要把首次重排代价算进去。

| 模型 | 216 MiB 问/s | 324 MiB 问/s | 216 MiB 段/s | 324 MiB 段/s | 16 段进程峰值变化 |
|---|---:|---:|---:|---:|---:|
| MPNet | 129.45 | 135.56 | 10.33 | 12.01 | 652.5 → 760.5 MiB |
| Nomic | 77.53 | 79.21 | 7.17 | 8.24 | 801.2 → 909.1 MiB |

[重复加载](encoder-tests.txt)还记录了每款三次热态和退出模型作用域后强制回收的托管堆与 RSS。退出后受控字节为零，托管堆约为 69 MiB，RSS 仍包含测试进程在此前各轮保留的页。实际服务应分别观察这三个数。

## 复测口径

- SDK 11.0.100，.NET 11.0.0 Release，关闭分层编译的 JIT，0x55 固定逻辑处理器 0、2、4、6。HTTP 客户端用 13–15。服务端 4 个工作者，4 个 CPU 许可，BERT 投影上限 4，最多合批 8 条，队列 32，等待上限 5 秒。对照为 ORT 1.20.1 CPUExecutionProvider，4 个工作者，每次 Run 单线程单条。本机有其它开发进程，亲和性不能隔离缓存、内存带宽和睿频。无 AMD、AVX-512 或其他 OS 复测。
- 每次原生计时独立进程。真实 dev 集按种子 1226、1227、1228 排序，混合档再用 123 加轮号打乱。四会话八路在途，单会话串行另计。HTTP 每个模型每轮重启服务，预热后连续测 1、8、32 路、混合和建库。读取完整正文逐条校验 ID 对应的向量、维度、范数、词元数和 Maomi 截断头。主档不重复请求，不缓存文本、向量或排名。
- 原生计时从提交到可用向量，HTTP 从客户端开始请求到读完整个向量。吞吐为成功数除以整轮秒数。P95 按升序第 ceil(0.95 N) 条，先逐条扣队列时间再算工作 P95。ORT 并行 API 的线程外等待未计入逐条耗时，整轮时间含调度，因此只用它对比吞吐。HTTP 各服务使用相同客户端口径。100 问中的 P99 仅代表第 99 条，32 段的 P99 为最大值。
- 初测期间观察到后台编译占用 CPU，个别四核轮次只获得约 1.2 核。保留首组三轮，另做三轮 HTTP 复测，附带同一二进制关闭动态限额的实验。GTE、多语 MiniLM、Granite、Nomic 原生也补做三轮。没有按模型挑选较快轮次替换初测。所有高负载测试依次执行，功能测试与构建另限核。
- 质量沿用[事前数值与检索门槛](../PLAN.md)。公开入口按键逐条校验，检索以 FP64 重归一化后精确内积，平局按原位置稳定排序。分组、小分差和截断见[检索表](retrieval.csv)与[临界查询](critical.csv)。索引新旧组合按同一模型和权重文件划分。不同量化格式不混库。固定 ID 的 [29 条三方复核](fixed-ids.json)用最早普通版、本轮快速版、PyTorch 对同一参考逐条比较，快速版与 PyTorch 最大分量差 1.565e−7。

## 重放与复算

在 `benchmarks/Embedding.Cpu` 执行。只需统计时无需模型和联网。保留第一轮的 results 文件。使用 [SHA-256](requests.sha256) 校验[压缩记录](requests.zip)。解包不覆盖不同内容。

```powershell
python round2/summarize.py unpack
python round2/report2.py
```

实测前按[第一轮准备步骤](../README.md)建立同一套模型、输入、ONNX 导出和旧向量。在独立目录保留第一轮二进制，或从 `0cd05ad` 另建只读对照树。下例假设其路径为 G:/embedding-r1。若自行构建，构建路径和时间会影响二进制摘要。已测[版本摘要](build.csv)以实际文件为准。新实验使用空的 R2 目录和空的 round2/raw，避免复用不同构建的记录。

```powershell
$env:EMBED_LAB='G:/embed-lab'
$env:EMBED_R2='G:/embed-r2'
$env:PYTHONPATH="$env:EMBED_LAB/py"
dotnet build . -c Release -p:Candidate=true -p:Tree=G:/embedding-r1 --artifacts-path "$env:EMBED_R2/obj-old" -o "$env:EMBED_R2/old"
dotnet build G:/embedding-r1/src/Maomi.LLM.Web -c Release --artifacts-path "$env:EMBED_R2/obj-old-web" -o "$env:EMBED_R2/old-web"
python round2/build.py full lean new new-web
python round2/manifest.py
python round2/ab.py
python round2/matrix2.py primary more
python round2/http2.py primary stress
python round2/matrix2.py jev
python round2/verify.py qa bulk
python round2/http2.py other
python round2/replay.py
python round2/single.py
python round2/graded2.py
python round2/capacity.py
python round2/validate.py
python round2/summarize.py archive
python round2/report2.py
./round2/regression.ps1
python encoder-checks/fixed_ids.py --base G:/maomi-embedding-base --dlls G:/embed-r2/new --models G:/models/maomi-bench --refs F:/workspace/maomi_llm/artifacts/embedding-community-current-20261209/qualified-final/reference --out round2
```

分钟级压测前，中文 BGE 有一轮 20 秒的到达率检查（后缀 `-steady`），留作原始记录。正式 60 秒按 `-minute` 单列。初期 `v1` 为共享投影更新前的开发快照，`-dev` 为 12 段小样本，只归档，不计正式表格。首轮对照文件名中的 `base` 是 b1ff39d 的普通版，`fast` 是第一轮快速版，第二轮 HTTP 行用末尾的 old/new 区分两次快速构建。原始语料、模型和向量保留在本机实验目录。

[平台报告](platform.md)记录四个 .NET 目标和两种 Native AOT 指令配置的独立包消费。第二轮纳入的数学、模型与 Web 项目用 [regression.ps1](regression.ps1) 回归。注意力测试中曾观察到线程分配计数在大数组用例间发生跳变，复现时输出和分数逐位一致。测试在允许时用 NoGCRegion 隔离测量，并保留原有零分配断言，不改变生产 GC 策略。

[中英文站点同步](site.py)仅改第二轮段落与新图表。用 MAOMI_DOCS 指向独立内容仓库，运行 `python round2/site.py`。启动本地文档站后运行 `python verify_site.py http://127.0.0.1:18594 --r2`。



## 归档及站点验收

从空目录解压后重新统计，rounds.csv、summary.csv、lengths.csv 和 RESULTS.md 与工作树文件逐字节相同。报告还读取两个阶段保留的历史汇总和质量表。独立文档仓库更新中英文各 5 页、7 份 SVG、6 份数据表。站点测试 37/37 通过。隔离的 Next.js 预览验证 10 个页面、图表及数据链接，Chromium 成功解码两种语言的全部新增图表。本地预览中外部统计服务出现 DNS 和 CSP 报错，未改站点安全配置。站点未部署，包未发布。

下次优先复核混合负载下短问的等待时间，以及大模型在 32 段场景的前馈投影开销。GTE 的独立复测达到 494.9 问/秒和 40.8 段/秒，但文档速度与 R1 接近，不能据此宣布稳定超过 ORT。

正式计时期间 main 又合入翻译调度更新 e7c6d5e。另从该提交导出隔离源码，覆盖本轮嵌入模型和测试改动，Release 构建并通过[Web 真实模型与队列回归](main-web.txt)。正式数字仍来自 0cd05ad 加本轮改动，没有用后来的调度代码替换测量基线。
