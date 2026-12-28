# 第三轮嵌入 CPU 实测

2026-12-26，Windows x64，i5-13600KF，.NET 11 Release。两版都从 e7c6d5e 的运行时出发。R2 是前一轮的快速实现，R3 为本轮本地开发版。[完整结果](RESULTS.md)按同一模型、文件、角色、输入和并发方式逐项比较。沿用[性能和质量门槛](../PLAN.md)、[输入规则](../MODELS.md)、[第一轮语料与参考环境](../README.md)，不重复计算早期默认版切换到 FP32 的收益。

三轮中位数下，12 款模型的 100 问与 32 段两项都达到本次最快已测同权重参考。吞吐达到 1.2 倍的分别有 6 款与 7 款，达到 1.5 倍的分别有 3 款与 1 款。英文 E5 短问仅有约 0.3% 的差距，三轮不足以说明有稳定优势。这里按公开 API 吞吐比较，单条延迟和 HTTP 服务要另看。

## 如何选配置

- **短问服务**。四个执行名额、批上限 8、允许 FP32，八路问题分别测得中文 BGE 522.3、MiniLM 932.6、英文 BGE 420.2、多语 E5 403.9 个完整向量/秒。相对本机 ORT 服务分别为 1.270、1.190、1.203、1.060 倍。英文 BGE 的 P95 为 28.2 ms，高于 ORT 的 25.4 ms。MiniLM 与多语 E5 的吞吐比 R2 低 2.2% 与 1.4%。四款加载在同一个服务，100 问轮流调用四个模型，吞吐从 492.0 到 493.9，P95 从 25.9 到 25.2 ms。
- **单条请求**。C# 单会话只保持一条在途，MiniLM 的 P95 从 2.49 到 2.35 ms，中文 BGE 从 3.52 到 3.75 ms。显式八条合批的 GTE 为 572.7 问/秒。四会话八路 GTE 为 516.0 问/秒和 41.0 段/秒，分别为本轮 ORT 的 1.056 和 1.063 倍。R2、R3 范围交叠，词表优化主要缩短加载时间。
- **离线建库**。中文 BGE 和 MiniLM 各 1,000 段用时 10.177、8.131 秒，分别处理 236,243 和 173,058 个有效词元。三轮均与第一轮快速实现逐位一致。Granite 在 32 段下从 31.74 提高到 38.52 段/秒，短问吞吐基本持平，单会话 P95 从 6.2 降到 5.7 ms。同样的 32 段，KaLM 的中位耗时从 14.334 降至 11.535 秒，Qwen3 从 15.789 降至 14.068 秒，仍超出 10 秒目标。Nomic 从 8.84 到 9.16 段/秒，每个模型实例多用 45 MiB，额外消耗对频繁加载的小批任务不一定划算。
- **查询与导入并存**。保持 8 路查询，用不同客户端限制后台文档并发。默认阈值 4 和 8 路文档时，多语 E5 的短问 P95 为 129.0 ms。仅将 `MAOMI_EMBEDDING_LONG_WORKERS` 调为 2 后为 88.9 ms，再将文档并发降到 2 为 42.8 ms。三组做完全部文档分别需要 1,070、1,069、1,170 ms。最后一组的总吞吐比第一组少 8.6%。英文 BGE 的对应短问 P95 为 96.3、75.9、41.0 ms。
- **不能把让行阈值当硬上限**。当短问和文档共享 8 个客户端时，英文 BGE 调低阈值后短问 P95 从 48.1 增至 51.5 ms。MiniLM 在独立客户端场景中仅调阈值从 25.2 增至 26.5 ms。缺省仍按原调度。短问不在排队时，长文可用满所有名额。服务端不能抢占已经提交的推理。若需要硬隔离，分别分配计算与队列预算。详见[调度语义](web.md)和[两类请求的最后完成时间](streams.csv)。

## 代码与取舍

1. [BERT 与 MiniLM](bert.md)把排序索引改为两倍槽位的 ushort 开放寻址表。保留 ID 0 和 65,535、重复项拒绝和未知词处理。每词元仍占 4 字节。五款单语模型的查询进程加载中位数各减少约 6–9 ms，未强制清空系统文件缓存。地址重排、展开和额外对齐没有稳定收益，未替换通用投影。
2. [Granite 窗口](../../../src/Maomi.LLM.Runtime.Embedding.Encoders/EncoderAttention.cs)从 8 个词元开始用打包路径。局部层不超过 65 个词元时全部互相可见。更长时每 6 行共用一次 QK 计算，行内只保留左右各 64 个键。两端按 16 个键对齐，最后一块单独处理。掩码在 Softmax 前应用，乘 V 时仅访问对齐起点到该组有效末端。最多使用 960 个分数。最终层只计算 CLS 时读取前 65 个可见键，保持与完整层相同的规约顺序。诊断模式仍返回所有位置。最早版本未统一最后一行的浮点操作，完整观察与 CLS 向量末位不一致。`beforeCLS` 保留该失败版的开发记录，已从正式矩阵分离。
3. [旋转位置系数](../../../src/Maomi.LLM.Runtime.Embedding.Encoders/EncoderRotary.cs)按模型实例共享，每款 128 KiB。Granite 按全局与局部两种频率分别建表，Nomic 使用单表。逐个位置检查 0–511 的标量和 SIMD 路径。仅改旋转表时 Granite 的 100 问成绩从 388.6 到 382.5 问/秒，12 段从 29.1 到 29.6 段/秒。Nomic 从 81.7 到 83.0 问/秒，文档从 8.21 到 8.27 段/秒。该项单独收益不稳定。
4. [Nomic 面板](../../../src/Maomi.LLM.Runtime.Embedding.Encoders/EncoderPanels.cs)只再缓存前 5 层独立门控，每层 9 MiB。其余 7 层沿用映射。32 段峰值中位数从 914.1 到 959.1 MiB。77 个面板共 369 MiB，在原 384 MiB 常量预留内扣除构造分配、词表字节和数组头后余约 12.1 MiB。[预算核算](panels.json)和[反复加载](regression.txt)另列，受控预留不是进程工作集上限。
5. [JevEmbed](jev.md)在快速路径按八路计算门控，128 词元起为宽下投影重排 512 × 16 的小块。每个工作者用约 32 KiB 临时存储。Qwen3 宽 2048 的注意力输出投影试验在 1,024 词元隐藏态上误差 0.001036，超过既定的 0.001。恢复该投影和末层原次序后为 0.000519。没有放宽精度要求。正式数据采用收紧后的构建。
6. [Granite 消融](window.py)每轮单独测 32 段，局部窗口版本与只在 65 词元内使用全注意力的版本分别为 38.22 和 31.97 段/秒。两者是最终 CLS 修复前的开发快照。另见[开发矩阵](ablate.py)，其中 rope 只换旋转表，panel 对 Granite 增加短窗全注意力，对 Nomic 增加门控面板。第一轮和第二轮结果保留在原目录。

## 计时与可信范围

同一组逻辑处理器 0、2、4、6，关闭分层 JIT，四会话、八路在途。HTTP 服务有 4 个 CPU 许可、4 个工作者，BERT 投影上限 4，批上限 8，队列 32，超时 5 秒。普通模型受控额度 2 GiB，JevEmbed 为 6 GiB。客户端绑定 13–15。不同高负载组依次运行，其他核仍有构建及功能检查，缓存、带宽和睿频未隔离。开发组和最终构建分开。无 AMD、AVX-512、其他系统或长期稳定性结论。

每轮用种子 1226 加轮号打乱，混合档再用 123 加轮号打乱。正式计时关闭诊断与结果缓存。每轮先算成功数除以整轮墙钟，P95 按升序第 ceil(0.95 N) 项。HTTP 从发请求到接收完整响应，文档生产者的完成时刻从同一轮开始计。验证模型、输入键、分量误差、单位范数、维度、词元和截断。先逐条扣除等待时间，再统计工作时间。32 段的 P99 等于最慢一段。三轮取中位并提供范围。单轮的非主模型 HTTP 与过载场景只用于功能判断。工作集和进程 CPU 受采样间隔和系统时钟精度影响。

原生对照为同源 ONNX Runtime 1.20.1 CPU 或 PyTorch 2.6.0 CPU。六个可导出模型的四个并行单线程 ORT 请求已重新测量，其余候选复用第一轮同权重、同输入量的各档完整三轮。每个任务取吞吐中位数最高的已测参考。HTTP 对照用同机 Python ORT 服务，含各自 JSON 和协议开销。不能把快于这个服务的倍数外推到所有生产部署。

## 安全性与兼容性

- R3 八路纯查询 2,000 条全部成功。四个主模型各 3 轮，其余各 1 轮。独立生产者和共享队列各档同时核对短问和文档。刻意限队列并发 64 时，中文 BGE、MiniLM 分别拒绝 82 和 67 条。并发 32 且排队上限 8 ms 时分别过期 46 和 26 条。恢复单路后的 400 条均成功。全矩阵 352 轮 HTTP 共 34,691 条成功、149 次 429、72 次 504，均无重试和传输失败。成功响应相对初版最大分量误差 3.875e−7。每组结束时等待、执行和活跃计算数为零，峰值受控内存和 CPU 名额没有越界。
- [内核和服务回归](regression.txt)覆盖 8 条 BCL 契约、全词表编号、264 组注意力、Granite 18 个边界长度的独立双精度参考、严格累加与关闭 FMA、队列取消与代次隔离。[五款 Encoders](encoders.json)各 29 条真实参考均通过。[固定 ID](fixed-ids.json)多语 E5 相对 PyTorch 最大分量差 1.565e−7。[独立包](bert.md)的 .NET 8–11 JIT、.NET 11 NativeAOT 指定 AVX2 和自动回退共 306/306 项通过。JevEmbed 另做 1,024 词元和真实文档的 JIT 与 AOT 对照。
- [站点示例](examples.txt)使用默认入口，原始 7,680 行候选分数、960 个排名与旧样例一致。混合检索输出与既有 JSON 逐字节一致。[分级回放](graded.json)确认 NFCorpus 的 1,100 个 MiniLM 向量字节摘要与第一轮相同。索引回放按同一模型、同权重、同预处理与切分版本进行，使用精确 FP64 余弦和平局稳定排序。生产近似索引、量化切换、不同模型和新模板要单独评估。保留原始索引和旧查询程序以便回滚。没有重跑前两轮已覆盖的下游 IVF 计时与分钟级到达率。

## 存量检索与归档检查

[49,068 次配对](numeric.csv)包含重复对照和保留的开发对照，最差一组为 Qwen3 长度档，最大分量误差 1.646e−6，最低余弦 0.99999999992256。[原始默认版和第一轮快速版](retrieval.csv)与[第二轮保存的向量](matched.csv)分别回放 14 个 MLQA 方向和 15 个帮助中心模型配置。每个方向独立比较旧查旧、旧查新、新查旧、新查新和新查混合库。混合库每隔一条换用新向量。全部方向的首位保持一致，MLQA 前十和帮助中心前三集合完全重合，未观察到 R@1/5/10、MRR@10 或 nDCG@10 下降。输入与向量摘要见[索引记录](indexes.csv)和[第二轮对照](matched-hashes.csv)。

针对本轮实际更改累加次序的 Granite、Nomic、KaLM 和 Qwen3，另取 MLQA 英文固定测试集全部 100 问，只保留它们对应的 100 个不同标注段落，沿用原始顺序。按同机 R2 构建重新生成旧库后，再用 R3 生成新库。新查询配旧库的 Recall@10 分别为 96%、98%、92%、83%。五组均无首位变化，Top10 集合完全重合。在这些配置下可以沿用旧库。该子集的干扰段落更少，不能用它与千段检索横比。[临界查询](matched-critical.csv)保留小分差复核依据。

[独立包长文本补测](long-consumer.csv)另含 90 项检查。使用 [long-consumer.ps1](long-consumer.ps1) 读取平台验证产生的本地包和消费者工程，针对 Granite、Nomic 两款模型回放 63–65、127–129、511–513。四个 JIT 和 .NET 11 Windows x64 AVX2 NativeAOT 均核对输出维度、实际词元、截断、基线摘要和资源归还。最大分量误差 3.279e−7。CSV 记实际长度，最后两行均为 512，末行输入 513 并截断。

[空目录复算](recheck.py)核对 715 轮记录，六份统计产物逐字节一致。站点更新中英文各五页、七张 SVG 和七份 CSV，站点测试 37/37 通过。隔离 Next.js 预览核对十页、图表与数据链接。Chromium 解码 14 张新图，英文页面在 390 像素宽度下无整页横向溢出。预览期间外部 Google Tag Manager 与 Clarity 统计请求连接关闭，本地图表和数据读取成功。未部署站点，未发布 NuGet。

后续优先复测 JevEmbed 上投影在 128–512 词元的开销，保留 Qwen3 隐藏态和末位一致性门槛。在线应分别检查英文 BGE 的尾延迟，以及低并发下中文 BGE 和 MiniLM 的波动。

## 重放与复算

从 `benchmarks/Embedding.Cpu` 执行。只复算时需要 Python、NumPy 和原仓库中保留的第一轮汇总，不需要启动模型。解包前核对 [SHA-256](requests.sha256)，拒绝覆盖不一致文件。

```powershell
python round3/summary.py unpack
python round3/report3.py
python round3/audit.py
python round3/recheck.py
```

[原始记录](requests.zip)含逐条 CSV、进程计时、服务配置和容量快照。[数值明细](vectors.zip)含向量配对的逐键误差，不含原文和模型文件。[构建摘要](build.csv)中的 large 为 Nomic 和 JevEmbed 正式计时的构建，new 为后续集成构建。两者之间更新了其他包的分词索引与 Granite 末层。JevEmbed 的旧版宽 2048 候选在正式运行这两款之前已替换。所有生产模型的质量复核与最终 HTTP 使用集成版本。重复构建的目录、PDB 和版本元数据会改变二进制摘要。

重做推理时按[第一轮](../README.md)准备 Python 依赖、模型、语料、参考导出与旧向量。另保留第二轮的原始 CSV 和 BIN。用新空目录，避免恢复旧的计时文件。基准只在新建的独立工作树执行。[基线补丁](baseline.zip)在 e7c6d5e 上还原第二轮生产代码，JevGqaAttention.cs 从两轮相同的文件复制。对照源码已与旧工作树的嵌入和调度代码核对。重放消融时保留相同的服务地址和可用逻辑核，关闭其他高负载测试。

```powershell
$env:EMBED_LAB='G:/embed-lab'
$env:EMBED_R3='G:/embed-r3-replay'
$env:PREVIOUS_VECTORS='G:/embed-r2'
$env:PYTHONPATH="$env:EMBED_LAB/py"
python records.py unpack
python round3/build.py
python round3/measure.py schedule
python round3/ablate.py
python round3/window.py
python round3/streams.py
python round3/suite.py manifest large small extra http overload qa bulk
python round3/graded.py
python round3/indexes.py
python round3/suite.py validate
python round3/summary.py archive
python round3/report3.py
python round3/audit.py
python round3/recheck.py
./round2/regression.ps1 -Work "$env:EMBED_R3/tests"
./round3/examples.ps1 -Work "$env:EMBED_R3/examples"
python encoder-checks/fixed_ids.py --base G:/maomi-embedding-base --dlls "$env:EMBED_R3/new" --models G:/models/maomi-bench --refs F:/workspace/maomi_llm/artifacts/embedding-community-current-20261209/qualified-final/reference --out round3
```

重放最终构建无需重新引入已修复的 CLS 问题。历史 `beforeCLS` 的 12 次进程测量只存在于归档中。切换机器时同步修改脚本中的盘符、CLI 和亲和性。站点同步用 `MAOMI_DOCS` 指向内容仓库，执行 `python round3/site3.py`。启动本地预览后执行 `python verify_site.py http://127.0.0.1:18594 --r2 --r3`。
