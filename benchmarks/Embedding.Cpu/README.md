# 文本嵌入 CPU 复测 · 2026-12-26

最新一轮见[长文窗口、门控投影与混跑实测](round3/README.md)。[第二轮](round2/README.md)保留已合并快速版与首批改进的对照。以下保留第一轮的复跑方式与历史数据。

先看 [实测结果及容量建议](RESULTS.md)、[全部 12 款模型的向量定义与回退条件](MODELS.md) 和 [事前门槛](PLAN.md)。本轮在 `codex/embedding-cpu` 工作树实施，基线为 `b1ff39d3f75765c442ba220c6fa1bc42bed39d48`。快速路径在本地开发版验证，未发布。

- [BERT 和 MiniLM](bert.md) 覆盖 5 款模型、8 种容器和精度组合、批次、取消、回退、Native AOT 和内存预算。[阶段剖析](profile/README.md) 含投影、激活、分词、Softmax、池化、快照与序列化。
- [Encoders 和 JevEmbed](encoders.md) 含隐藏层对照、[固定 ID 三引擎复测](encoder-checks/fixed-ids.csv)、[重排核算](encoder-checks/panels.json)、独立消费及 [JevEmbed 未采用的方案](encoder-checks/jev-ablation/README.md)。
- [Web 队列与生命周期](web.md) 和 [配置](../../src/Maomi.LLM.Web/README.md) 说明单条 HTTP 接口、独立工作区、排队、取消与卸载。
- [分级检索](graded/README.md)、[文档写入、精确检索、IVF、BM25 与 RRF](downstream/README.md)、[历史示例逐项核对](examples-check/README.md) 各自保留样本和复算方法。

## 输入与版本

Windows 10.0.26300 x64，Core i5-13600KF，64 GiB，.NET SDK 11.0.100、运行时 11.0.0、Release JIT、禁用分层编译。用 0x55 选择逻辑处理器 0、2、4、6，单核试验另列。正式高负载脚本逐个执行。HTTP 客户端在 12–15，追加的模板、重试、分钟级测试移至 8–11。未锁频，其余核心上有独立翻译任务和限核构建，后半程翻译也使用了 12–15，可能影响客户端、睿频、缓存与内存带宽。进程亲和性不能保证整机独占，临界差异需在目标机器交替复核。本机能运行 AVX2/FMA。浮点面板没有 AVX-VNNI 整数指令路径，未据此推断量化收益。未获得可用 AMD、AVX-512 或多机实测。

[目录与 SHA-256](results/assets.json) 包括分词文件、配置、上游固定 revision 和实际权重。F16/BF16 来源经 FP32 展开，GGUF F32、F16、Q8_0 的同文件比较独立，转换工具见仓库 tools。首次旧向量采集使用 [initial](results/initial.csv) 驱动。正式 [构建摘要](results/build.csv) 之后，五款 Encoders 换用 [二次优化 DLL](results/encoders-v2.csv)，[服务摘要](results/web-v2.csv) 另列。首次 r0 被替换的记录带 `v1-`，不计入最终成绩。可用 [运行时清单](results/dotnet.txt) 复查 SDK 和运行时。

参考环境为 Python 3.12.4，numpy 1.26.4、psutil 6.0.0、aiohttp 3.13.5、tokenizers 0.22.2、transformers 4.57.6、huggingface-hub 0.36.0、safetensors 0.6.2、torch 2.6.0+cpu、onnx 1.17.0、onnxruntime 1.20.1。Granite、Nomic 另用 torch 2.8.0+cpu 与 transformers 5.27.0。脚本默认复用本机的两个 Python 环境，移机时替换 [references.ps1](references.ps1) 和 [extended.ps1](extended.ps1) 中的解释器路径。所有模型以本地文件加载，禁止执行仓库远程代码。

[参考实现](reference.py) 用原始 tokenizer.json 和相同的角色化文本，先按模型规则处理特殊标记，超限时保留尾标记。PyTorch 用 FP32、eval、inference_mode、eager，KaLM 显式提供非因果掩码，Qwen3 取最后有效行，Nomic 归一化前先 LayerNorm。ONNX Runtime 为 CPUExecutionProvider，默认图优化，inter-op 为 1，intra-op 分别为 4 或 1。BGE、两种 E5、GTE 经 torch.onnx.export 动态批次及长度、opset 17 导出最后隐藏状态，MiniLM 直接使用同源 ONNX，逐项验证向量。[导出程序](reference.py) 写入六个 .onnx.sha256。模型外的池化、掩码、归一化计入时间。没有把不同量化文件或默认前缀不同的服务当作同权重参考。本轮未跑 OpenVINO、TEI、FastEmbed 或 llama.cpp，不能外推这些引擎。

## 语料、抽样与指标

[清单](results/corpus.json) 记录了每份确定性输入的条数和摘要。原文、原模型和二进制向量保留在独立实验目录，仓库只保存生成程序、标识、数值和计时。

1. [MLQA V1](https://github.com/facebookresearch/MLQA) 为 CC BY-SA 3.0，Lewis 等，跨语言问题与答案段落的人工对齐。原始 zip SHA-256 为 `246e8089933d13007fe80684d5c5c0713d6834cf8b3b4a0ec7c66f0a0d2baac8`。按 [prepare.py](prepare.py) 取 test 的 en/zh 文档各 1,000 段，每个文档语言各取 100 中问和 100 英问。以 SHA-256(UTF8("1226:" + 原文)) 排序去重，保留同题所有标注与源 ID，补库先选正例同标题段落。一个原段一块，零重叠。跨语言查询直接用对应语言对的标注。无标注按不相关计，存在漏标可能。
2. dev 只取不在该文档语言留出库标题集合的文章，先保留前 12 题的标题供预热，从中选 10 题。其余取 100 道不同问题、32 个不同段落。问题与段落可来自同一篇开发集文章。性能调参与主档重放同一开发集，质量只用留出集，千段复测只在配置确定后重放测试库。三轮按 Python Random(1226 + r) 打乱，混合请求再以 123 + r 打乱，所有引擎同一轮顺序一致。主档无重复输入，不缓存分词结果、向量或查询结果。
3. [站点帮助中心](https://docs.whuanle.cn/api/docs/zh/maomi_runtime/data/embedding-search-20261222.json) 保留 20 问 × 8 段的中英文四方向、业务改写、同类业务、数字、混合技术词及 E401/E403。与 1,000 段任务分开。小库命中要求正确段落独占第一，只看 Top3 集合重合。分级任务另用 [BEIR NFCorpus](graded/README.md) 的 100 问、1,000 篇、1,057 个相关性判断，原始分级和多答案完整保留。该子集限本地研究，未分发原文。
4. 筛选时参考了 [MTEB](https://github.com/embeddings-benchmark/mteb)、[C-MTEB](https://github.com/FlagOpen/FlagEmbedding/blob/master/research/C_MTEB/README.md) 收录的 T2Ranking、DuReader，以及 [MIRACL](https://huggingface.co/datasets/miracl/miracl)、[Mr.TyDi](https://huggingface.co/datasets/castorini/mr-tydi)、[BEIR](https://github.com/beir-cellar/beir)。中文单语或各语种独立检索无法直接提供所需的中英双向段落标注。选择能固定同一语料版本、许可、双向标注的 MLQA，再用 NFCorpus 补多相关和分级。这里没有完整榜单成绩。

[quality.py](quality.py) 读取旧版保存的小端 FP32 向量和逐行 ID。相同空间内用 FP64 重归一化后全量内积，稳定排序时保留候选原顺序。Recall@k 为命中相关数除以相关总数，MRR@10 为前十首个相关名次的倒数，nDCG@10 用 (2^等级 − 1)/log2(名次 + 1) 后除以理想 DCG，最后逐题宏平均。按查询长度、正确段落被截断、前两名分差小于 0.01、错误码分组。[临界题](results/critical.csv) 记录首位变化、NN 分差小于 0.001 或集合变化。小分差不等于错误。旧/新用 O/N 表示，NM 将偶数位置的旧文档和奇数位置的新文档交替放入同一库。先看 [原始索引摘要](results/indexes.csv)，再核对 [明确导出的分词 ID](results/ids.csv)、[误差](results/numeric.csv)、[逐向量误差压缩包](results/components.zip) 和 [排序](results/retrieval.csv)。

## 复跑

所有命令从本目录执行。复算已归档的时间数据只需 Python、numpy 和本目录文件。解压前核对摘要并拒绝覆盖不同内容。

```powershell
python records.py unpack
python stats.py
python report.py
```

全量测量请用单独工作目录，以下命令写入 results。基线树应指向上述提交。Windows 下把基线 JevEmbed 的 unicode-categories.json 从 Git blob 恢复为 LF，保持原哈希。当前树已有 .gitattributes 规则。按目录下载原始文件后配置路径。EMBED_MINI 包含 MiniLM Safetensors、分词器和 onnx/model.onnx。另放三个对应 GGUF 到 EMBED_SOURCE/minilm-l6-v2。

```powershell
$env:EMBED_BASE = 'G:/maomi-embedding-base'
$env:EMBED_LAB = 'G:/embed-lab'
$env:EMBED_SOURCE = 'G:/models/maomi-bench'
$env:EMBED_MINI = 'F:/workspace/maomi_llm/artifacts/models/embedding'
$env:EMBED_SITE = 'F:/workspace/maomi-docs/docs/zh/maomi_runtime/data/embedding-search-20261222.json'
python prepare.py
./build.ps1 -Base $env:EMBED_BASE -Lab $env:EMBED_LAB
python run.py base help qa
python matrix.py native lengths qa sweep
./references.ps1
python follow.py primary stress extra
./extended.ps1
python steady.py
python quality.py --check --complete
python stats.py
python report.py
python records.py pack
./packages.ps1
```

`EMBED_RESUME=1` 仅用于同一源码、输入和配置下补录已中断的本地 API 与参考记录。遇到服务异常时先检查实验目录 enabled 中的模型，避免加载无关模型。单独复现第二轮消融用 `python trial.py`，按当前源码移除分块注意力与融合操作构造上一版。临时打包用 `python jev_trial.py`。站点仅在设置好独立 MAOMI_DOCS 内容根目录后执行 `python site_docs.py`，这会更新中英文图表、数据和标记段落。

## 计时与限制

- 原生 API 中 w 表示独立会话数、c 表示在途请求数，`w1c8-batch` 是显式提交 8 条，末批按余量处理。t 和 b 表示参考引擎线程和每批大小。`w4t1b1` 是 ORT 共享会话的四路并行，每次一个线程。参考 API 延迟从进入编码开始，不含上游等待，跨引擎只用整轮吞吐做容量比较。并发服务按 HTTP 端到端比较。
- HTTP 名称中的 w、b、t、p、c 依次为工作槽、最大批数、BERT 单任务线程上限、快速开关、客户端数。旧服务不识别这些调度设置。[客户端](service.py) 使用回环、连接复用、同一单条 JSON 契约，读完响应体计时结束。逐请求验证模型、维度、范数、向量与旧版对应关系，新服务额外核对词元数和截断。整轮墙钟还包含客户端解析与检查。参考适配层为 [aiohttp + 共享 ORT](ort_server.py)，含 Python 调度和序列化。无隐含服务重试。
- [逐轮](results/rounds.csv) 用成功数 × 1000 / ms、有效词元 × 1000 / ms、每百万词元秒数 1000 × ms / tokens。P50/P95/P99 取升序第 ceil(p × n) 项，work95 按每条耗时扣等待后计算。主档零重试。固定速率另列计划到达时间，时限命中率分母含拒绝和失败。CPU 为进程处理器毫秒，除以成功数得单向量成本，除以整轮毫秒得平均核数。短轮次受系统 CPU 计时粒度影响。
- [汇总](results/summary.csv) 逐配置给各列中位数和最小、最大值。原生进程峰值用 PeakWorkingSet，服务每 20 ms 采样，steady 是轮末样本。受控峰值以字节计，工作集为 MiB。若参考进程连续跑多档，进程峰值含前档。分配为原生 API 进程托管分配差，HTTP 与早期参考未采集的项留空。首调用含打包和 JIT，不能直接当纯打包时间。长度实验见 [lengths](results/lengths.csv)，w4c8 受其它请求干扰，单句用 w1c1。
- [原始计时包](results/requests.zip) 配套 [SHA-256](results/requests.sha256)。.time 是 API 进程摘要，.json 是 HTTP 配置和容量快照，.csv 是逐请求记录。32 段的 P99 只是最大值。单轮调参、负实验、重复负载、短时突发与正式三轮主档分别解释。
