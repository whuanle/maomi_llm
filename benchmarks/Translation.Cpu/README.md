# 翻译推理的 CPU 成本和并发容量

2026-12-23，Windows 11 10.0.26300、Core i5-13600KF、64 GiB、.NET 11.0.100 SDK、11.0.0 Release JIT。独立工作树 `G:\maomi-translation`，分支 `codex/translation-cpu-20261223`。原版从 `7217dedb8350288895d013a9f70288f622d6910c` 分离到 `G:\maomi-translation-base`。两份树使用相同固定配置，原版三个 closed-config.json 需按 Git 对象的 LF 检出，CRLF 会使摘要校验失败。主工作区原有工作不参与构建。

[第五轮 AMD 共享工作线程与 CT2](round5/README.md) · [第四轮 Marian F32 与低并发调度](round4/README.md) · [第三轮解码合批与 CTranslate2 对照](round3/README.md) · [实测结果](RESULTS.md) · [四核八路配置和倍率](capacity.csv) · [留出集质量与签名](quality.csv) · [构建摘要](validation/builds.csv) · [逐轮数据](rounds.csv) · [各档中位数及范围](summary.csv) · [逐句对照](equivalence.csv) · [阶段耗时](stages.csv) · [按长度分组](lengths.csv) · [阶段调用、CPU 和分配](resources/totals.csv) · [流式事件](stream.csv)

## 选择入口和权重

| 模型 | 实测输入与精度 | 默认生成 | 独立 C# / Web |
| --- | --- | --- | --- |
| QingYi-MT 140M | 771fd312 的模型目录，INT8，SentencePiece，en ↔ zh / zh-hans | 两个候选，惩罚 1.05，禁止重复四元组 | 同步 Run、Translate、RunBatch，Web 最多四组，每组最多两句 |
| OPUS-MT en-zh | 从 Marian 转换的 F32、F16、Q8_0 GGUF，SentencePiece | 英译简中，贪心 | 同步和流式 C# |
| SMALL-100 | 原始和导出 Safetensors，目标语言标签随源序列输入 | 多语贪心 | 同步和流式 C#，Web 直接读原始文件，四个会话共享 PackedAdapter 的只读权重 |
| M2M100-418M | 转换 F32 Safetensors，源语言标签，解码器强制首个目标语言 ID | 多语贪心 | 同步和流式 C# |
| PLaMo 3 Translate 0.8B | BF16 及 Q4_K、Q4_K_M、Q8_0，原生提示，简中用 zh-hans | 单候选，支持模型专用结束标记 | 同步、流式、批量 C#，Web 按实际提示长度合批 |
| Hy-MT3 1.8B | BF16 及上述三种 GGUF，独立指令模板 | 单候选，简中用 zh | 同上 |
| IndexTranslate 2B | BF16 及上述三种 GGUF，含卷积及线性注意力状态 | 单候选，简中用 zh | 同上 |

Web 使用模型目录登记的原始权重。GGUF 组合走独立 C# 进程。QingYi 的 `model.bin` SHA-256 为 `27684505978dfa1aa7f2a2dd391e7183111c5a65fb328b561b47b9c966291025`。其他文件及模型版本见 [轻量权重](encoder/weights.json)、[解码器权重](decoder/results/identities.csv) 和 [上游执行与转换](reference/README.md)。各模型的输入 ID 摘要和模板前后长度在 [lengths](reference/lengths/)。每个结果的 assembly 字段对应实际执行的 DLL。

## 试验设计

每款模型的共同挑战目标是同任务最快可比 CPU 引擎吞吐的 1.2 倍，另查 1.5 倍空间。QingYi 还要求单实例八路消除串行锁，Marian 检查小矩阵分片，多语模型检查词表读量，三款自回归模型检查预填充和每步复用。精确路径要求原版和新版最终词元、文本及停止原因一致。不同精度、候选数、转换来源与排队政策分开统计。CT2 默认策略的实测与 C# 自由生成存在分歧，口径见 [固定前缀](reference/prefix/comparison.v5.json) 与 [独立评分](reference/audit/)。

- 主进程亲和掩码 85，逻辑 CPU 0、2、4、6，AVX2、FMA、AVX-VNNI，未提供 AVX-512。使用 `formal.lock` 轮流占用这组核，关闭分层编译。其他核的质量验证仍可能争用内存带宽和整机功耗。单核用掩码 1，默认资源用 0。诊断报告单列实际亲和性。
- FLORES-200 语料归 Meta AI / NLLB Team，按 CC BY-SA 4.0 分发，摘编、抽样和双语对齐见 [清单](reference/data/manifest.json)。每个主方向 dev 分五档，每档 20 句，独立预热 10 句。种子 20261223 加轮号。完整 devtest 每方向 1,012 句。业务用例自拟，异常输入、上下文边界、字幕与长文另测。
- 一次请求包括原始字符串、分词、模板、编码或预填充、完整生成、停止和反分词。模型加载和预热独立记录。Runner 的 clients 为闭环客户端数，workers 为可同时占用的会话数，线程上限另传。文件名 b2 只对 QingYi 生效。其余模型的生成计数按公开结果，可能包含 EOS 和强制语言标记。跨模型比较用成功句和源 Unicode 标量吞吐。
- 先对每轮成功项取 P50 中位数、P95/P99 向上取整，再跨轮取中位数和最小、最大值。原始 Runner 的 P50 用最近秩，复算表统一用中位数。100 句的 P99 仅反映这一小组尾部。每成功句 CPU 含失败尝试成本，峰值为进程历史最高工作集，受控字节为加载器预算高水位，托管分配为整个计时区间累计。SLO 列给出 500 ms 和 2 s 内完整成功数除以整轮墙钟。
- HTTP 从客户端发起到完整读回。每个成功请求先减自己响应头里的排队时间再取服务 P95。队满、超时、空输出、达到上限、取消、停用均不计成功。早期基线遇忙立即返回 429，拒绝请求也消耗墙钟。混合模型共用翻译许可，队首大模型可能导致短句等待。
- 调整线程和语料前使用的同步信号量可能让连续请求抢先，[初期结果](results/) 保留作异常轮。正式采用异步信号量等待和每轮相同排列。引擎内部具体执行先后仍由操作系统调度。[参考引擎线程配置](reference/formal/choices.json) 在调优集选出。

## 模型专用变化

QingYi 的 CPU 时间主要用于矩阵投影。第一轮用每列补偿消掉有符号权重与无符号激活的偏移。第二轮对校验后的私有文件副本按 16 输出 × 4 字节重排，每个权重只存一次，词嵌入和输出词表共用地址。最坏中间积 3072 × 255 × 128 仍在 Int32 内。第三轮把锁内的整句推理改成按需借还独立编码缓冲、KV 和候选。第四轮对单行和双行打散点积依赖链，共享四行权重读取。搜索加 offset 后再比较，保持词元升序和平局规则。归一化继续逐项 MathF.Exp、double 顺序求和。第五轮只在至少 8 Mi 次乘加时借用剩余 CPU，列边界按 16 对齐。无 VNNI 或较早框架走原 AVX2、标量路径。

对照 [JIT 汇编](validation/qingyi-vnni.asm) 时，将 `DOTNET_TieredCompilation` 设为 0，`DOTNET_JitDisasm` 设为 `Maomi.LLM.Runtime.Models.Translation.QingYi.Linear:ProjectPacked`，`DOTNET_JitStdOutFile` 指向一个新文件，再用生成 pair 的同一 Runner 翻译一个预热清单和一条 dev 输入。首行摘要与正式英中单句构建一致。

[单因素探针](probe-v1.json)、[重排](probe-v2.json)、[多工作区与搜索](probe-v4.json)、[借核](probe-v5.json) 使用的资源数见各自摘要。额外试过同时累计四个向量的注意力值，三个双 E 核轮次相对原实现一慢两快且尾部不稳定，已撤回，保留 [诊断](attention/)。计时构建不含探针。单核 [trace](trace/) 中 project 含 vocab，encode、first 和 decode 也各自包含内部投影，不可叠加。Bytes 仅为每四行一次权重读取的逻辑估算，未测 DRAM。

[Marian 与多语模型](encoder/README.md) 列出六种布局的编码、交叉注意力、解码、词表投影、打包失败回退和独立包验证。[三种解码器](decoder/README.md) 列出混合量化、固定前缀、缓存、各布局和合批对照。专用内核仅编译进各模型包。Core 提供原有执行许可。模板只缓存严格匹配的固定部分，源句、候选和推理状态归各自请求所有。

## 复现

在 Windows PowerShell、仓库根目录执行。先按 [reference](reference/README.md) 准备 Python 环境、模型与语料。使用可写的独立临时目录。路径可通过 MT_LAB、MT_ASSETS、MT_MODELS 和项目属性 DocsRoot 指定。原始目录名 v4、v5、check、candidate 保留实验时的构建身份，单句优化后的留档构建为 release，加入双行补位后的构建为 pair。当前代码重建时两者使用相同源码。复测写入新目录，已有目标文件会跳过。

```powershell
$env:MT_LAB = 'G:/mt-lab'
$env:MT_MODELS = 'G:/models/maomi-bench'
$env:MT_ASSETS = 'F:/workspace/maomi_llm/artifacts'
$bench = 'benchmarks/Translation.Cpu'
$original = 'G:/maomi-translation-base/src'
dotnet build "$bench/Runner" -c Release --artifacts-path "$env:MT_LAB/base" -p:SourceRootDir=$original -p:NuGetAudit=false
dotnet build "$bench/Runner" -c Release --artifacts-path "$env:MT_LAB/release" -p:PackedM2M=true -p:PackedMarian=true -p:NuGetAudit=false
python "$bench/run.py" --versions base release --directions en-zh zh-en --clients 1 8 32 --rounds 3 --output rerun
python "$bench/run.py" --versions base release --directions en-zh zh-en --clients 8 --split devtest --rounds 1 --output new-acceptance
python "$bench/run.py" --versions base release --clients 8 --models marian-q8_0 marian-f16 marian-f32 small100 m2m100 --rounds 3 --output new-matrix
python "$bench/run.py" --versions base release --clients 8 --workers 1 --models plamo hunyuan index --rounds 1 --output new-decoder
python "$bench/profile.py" "G:/maomi-translation-base" "$env:MT_LAB/prof-base"
python "$bench/profile.py" . "$env:MT_LAB/prof-pair"
python "$bench/profile_series.py"
python "$bench/resources.py" G:/maomi-translation-base --core 16
python "$bench/consume.py"
python "$bench/report.py"
```

[Documents](Documents/) 读取带句界的摘编，验证原始片段、文档 ID 和段落顺序。原版和候选分别构建到 doc-base、doc-opt，运行 `python benchmarks/Translation.Cpu/suite.py documents`。另加 `-p:TokenBudget=true` 构建，调用 `Documents.dll model.bin data output.json 4 85`，可按实际分词、文本元素边界和 48 词元压力预算递归拆分。输出超限时先拆分再重试。独立句翻译只保证片段次序，跨句指代与术语需要人工复核。

[Streaming](Streaming/) 构建到 stream 后运行 `suite.py stream`。解码器和 Marian、M2M100 的事件为十进制生成 ID，按次序与 GeneratedTokenIds 比较。最后通过完成对象取得可显示译文。慢读每个事件额外等待 50 ms。QingYi 通过 Run 返回完整译文。Web 的 POST /v1/translations 返回单个 JSON 对象。

用 [多行参考](reference/converted_batch.py) 在独立 tune 语料选择批量和线程，再按同一排列测 dev，命令见 [参考引擎](reference/README.md)。补测 QingYi 的单核、系统亲和性、2/4/16 路和贪心对照时，把 Runner 另构建到 check，运行 `python benchmarks/Translation.Cpu/suite.py sweep`。

将原版 Web 和候选 Web 分别构建到 web-base、web-check，用 `suite.py http` 运行。独立目录中的模型是权重的只读硬链接或副本。测试进程只绑定本机回环地址。启停标记放在独立目录中。队列参数、超时、动态合批与逐行错误见 [Web 配置](../../src/Maomi.LLM.Web/README.md)。[示例](Examples/) 直接编译文档仓库 TranslationDemo.cs。测试可执行项目构建到 test-final，示例构建到 example 后运行 `suite.py checks`。输出见 [validation](validation/)。


## 双行与连续合批

第一阶段的 [continuous-results](continuous-results/) 用调优集比较 4×1、4×2、2×4 和 1×8。这里第一个数字是同步计算工作区数，第二个数字是每个工作区同时解码的句子数。每句最多有两个候选。完成一行立刻通知客户端并发下一行。第二阶段用最终的 Begin、Advance、Step 实现重跑，见 [continuous-final](continuous-final/)。两次均为内核实验。

[Batch](Batch/) 在同一个翻译器上调用公开的 `Run` 或 `RunBatch`。在途句子数固定时，批量大小决定同时调用的数量。八句分成四组，每组两句时，四个工作区都可使用。八句分成一组时，两个解码位置持续补入下一句，整组译完才返回。每个任务的响应时间都记到调用完成。工作区与 CPU 许可分别限额，检查释放后的预留字节和活动会话。[批量逐词元回放](batch_replay.py) 单独构建插桩副本，不参与测速。

```powershell
dotnet build "$bench/Runner" -c Release --artifacts-path "$env:MT_LAB/pair" -p:PackedM2M=true -p:PackedMarian=true -p:NuGetAudit=false
dotnet build "$bench/Batch" -c Release --artifacts-path "$env:MT_LAB/batch" -p:NuGetAudit=false
dotnet build "$bench/Documents" -c Release --artifacts-path "$env:MT_LAB/doc-solo" -p:NuGetAudit=false
dotnet build "$bench/Documents" -c Release --artifacts-path "$env:MT_LAB/doc-pair" -p:Continuous=true -p:NuGetAudit=false
dotnet build src/Maomi.LLM.Web -c Release --artifacts-path "$env:MT_LAB/web-small" -p:NuGetAudit=false
$env:MT_WEB = 'web-small'
dotnet build "$bench/Runner" -c Release --artifacts-path "$env:MT_LAB/marian-batch" -p:BatchedMarian=true -p:NuGetAudit=false
python "$bench/run.py" --models marian-f32 --versions base marian-batch --clients 8 --workers 8 --rounds 3 --output marian-batched
python "$bench/run.py" --models marian-f32 --versions marian-batch --clients 1 32 --workers 8 --rounds 1 --output marian-batched
python "$bench/continuous.py"
python "$bench/pair_series.py"
python "$bench/pair_series.py" --acceptance-mask 1280
python "$bench/pair_series.py" --documents
python "$bench/batch_replay.py" --cores 8 10
python "$bench/reference/prefix/check.py" --label pair
python "$bench/pair_http.py"
python "$bench/arrival.py"
python "$bench/arrival.py" --soak
python "$bench/arrival.py" --soak 30
python "$bench/arrival.py" --refine
python "$bench/concurrent_load.py"
python "$bench/web_checks.py"
python "$bench/mixed.py"
python "$bench/threshold.py"
python "$bench/threshold_dev.py"
python "$bench/threshold_dev.py" --explicit-budget
python "$bench/reference/quiet_series.py" --builds base release pair double single batch
python "$bench/quiet_edges.py"
python "$bench/reference/batch_ct2.py" --config 8 1 4 --split devtest
python "$bench/report.py"
python "$bench/audit_service.py"
python "$bench/quality.py"
python "$bench/capacity.py"
python "$bench/builds.py"
```

[多实例对照](replicas.py) 固定相同 CPU 掩码，模型和调度器均独立，按每实例 4、2、1 个许可对比共享实例。服务端只从队首选择同代、同模型、同方向和长度相近的任务。脚本通过 MT_WEB 选择候选，通过 MT_HTTP_ROOT 为并行运行的验证进程隔离模型启停标记。只记录本地回环接口的状态、译文与排队指标。[取消检查](service_cases.py) 同时覆盖等待和生成期间的断连。

## HTTP 对照版本

`web-small` 对应当前服务代码。为重建前两个实验版本，把当前源码复制到独立目录，在副本中依次执行下面的步骤。[串行版本](experiments/serialized-small.patch) 还原 SMALL-100 逐句处理和较早的调度器。[连续补位实验](experiments/rolling.patch) 给 QingYi 增加同步回调，计算完一行就交回该请求，再从队首取相容的新句子。每次最多服务 16 句。补丁按顺序应用，两个版本共用相同的权重和四核配额。

```powershell
git apply --ignore-space-change benchmarks/Translation.Cpu/experiments/serialized-small.patch
dotnet build src/Maomi.LLM.Web -c Release --artifacts-path "$env:MT_LAB/web-pair" -p:NuGetAudit=false
git apply --ignore-space-change benchmarks/Translation.Cpu/experiments/rolling.patch
dotnet build src/Maomi.LLM.Web -c Release --artifacts-path "$env:MT_LAB/web-flow" -p:NuGetAudit=false
```

在主实验目录执行 `python benchmarks/Translation.Cpu/http_compare.py`，每轮切换独立请求、队首配对和连续补位的启动次序。执行 `small_http.py` 确认八路三轮的 SMALL-100 输出，附加 `--clients 1 32 --rounds 1` 测两端。两项脚本都在 http 目录留存逐请求结果。`pair_http.py` 的 `MT_WEB` 变量选择服务构建，分别测双句开关、超时、异常、队满、持续固定到达率、突发、恢复、部分断连和混合语言。`arrival.py` 每轮重启服务，预热后按 24、32、40 句/秒轮换压力。每轮每档三次排列双向清单，共 600 条，三轮合计 1,800 条。加 `--refine` 按相同三轮排列补测每秒 28、30、32 句，保留两组不同时间的 32 句/秒记录。加 `--soak` 在新的服务进程按每秒 24 句重排 36 次，连续发送 7,200 句。用 `--soak 30` 按每秒 30 句再发 9,000 句。两次启动独立服务，按计划发送时刻归入[每分钟统计](validation/http-minutes.csv)，时延同时提供从实际发起和从计划发起到完成的两种口径。每秒记录一次包括客户端线程池待运行项的未完成请求数和服务进程工作集。HTTP 脚本执行期间将 MT_WEB 指向 web-small。Web 集成检查调用 `web_checks.py` 和 `mixed.py`，可用 `MT_CHECK_MASK` 指定独立 CPU 掩码。构建目录只带 HTTP API，本地 `dotnet publish` 产生完整静态站点后再用 `tests/Maomi.LLM.Web.Tests.ps1 -Executable <发布目录>/Maomi.LLM.Web.exe` 检查整站。

单核阶段诊断调用 `profile_series.py`，对原版与候选按轮调换先后。另在 Windows 用 `resources.py` 记录调用计数、线程周期数、线程 CPU 时间与当前线程的托管分配。GetThreadTimes 的计费粒度较大，短调用会读到 0，按每方向 100 句累计。每个投影额外读取多个计数器，会放大短算子的开销。weightReads 估算每四行扫描一遍 INT8 矩阵的字节数，outputWrites 计入所有输出 float，其他阶段包含嵌套调用。两份诊断都逐句核对源 ID、输出 ID 与最终结果。

[双实例冷启动](concurrent_load.py)在临时目录复用 Runner 的 Engine 类型和真实模型适配器，按布局独立启动新进程。两条线程同时加载各自的权重与运行时，各用两个许可，等两个实例都加载后再同时翻译 dev 中不同的两条输入。释放时逐实例断言受控预算归零。工作集分别在构建前、加载后、首次并发完成、释放后和显式回收后采集。每组进程只有一次启动，未清操作系统文件缓存。[原始记录](concurrent-load/)

## 复算顺序

先运行 [encoder 的逐句核对](encoder/README.md)、[大模型留出集](decoder/README.md) 和 [CT2 对照](reference/README.md)。收齐 Windows 与 Linux 的原始结果后，从仓库根目录使用安装了 SacreBLEU 的 Python 环境依次执行 `report.py`、`capacity.py`、`audit_service.py` 和 `quality.py`。前两项从逐轮文件复算容量，后两项校验各模型的金样和评分签名。仅在测量构建仍在 MT_LAB 下时运行 `builds.py`，它读取实际二进制的摘要。

## AMD Linux 重放

Ryzen 7 8745H，Ubuntu 26.04、Linux 7.0.0-22，CPU 0–3，掩码 15。将 Runner 从基线与候选分别按 `dotnet publish -c Release -f net11.0 -r linux-x64 --self-contained true` 发布到 base 和 release。另用 `-p:BatchedMarian=true` 发布 Runner 到 marian-batch。Batch 发布到 pairs，三款解码器基准发布到 batch。启用可逆布局的参数与 Windows 相同。复制 qingyi 模型目录、models 下的其余权重、converted 下的 F32 参考和 reference/data。将 linux_*.py、decoder/batch_result.py 以及 reference 下的 ct2.py、corpus.py、batch_ct2.py、converted_batch.py、converted_cpu.py、hf_cpu.py 放在同级。按 [reference](reference/README.md) 安装依赖。独立环境可用 PYTHONPATH 指定，工作目录只用于本次重放。先单独执行 linux_series.py，再运行其余测试，进程通过目录锁轮流使用相同的 CPU。

```bash
python3.12 linux_series.py
python3.12 batch_ct2.py --cpus 0,1,2,3 --model qingyi --out out/batched --lock formal.lock
python3.12 converted_batch.py --cpus 0,1,2,3 --weights models --converted converted --out out/converted-batched --lock formal.lock
python3.12 linux_acceptance.py
python3.12 linux_pairs.py
python3.12 linux_pairs.py --split devtest
python3.12 linux_pairs.py --clients 32
python3.12 linux_models.py --models marian-f32 marian-f16 marian-q8_0 small100 m2m100 --rounds 3
python3.12 linux_models.py --native-only --clients 1 32 --models marian-f32 marian-f16 marian-q8_0 small100 m2m100
python3.12 linux_models.py --native-only --workers 2 --models small100 m2m100 marian-f16
python3.12 linux_models.py --native-only --workers 1 --models small100 m2m100 marian-f16
python3.12 linux_models.py --models plamo hunyuan index
python3.12 linux_models.py --decoder-partitions --workers 2
python3.12 linux_models.py --decoder-partitions --workers 4
python3.12 linux_models.py --marian-batch --rounds 3
python3.12 linux_models.py --marian-batch --clients 1 32
python3.12 threshold_dev.py
python3.12 linux_reverse.py
python3.12 linux_reverse.py --m2m100
```

在 Windows 跑完 threshold.py 后将生成的 threshold-1/build/bin/Runner/release/Maomi.LLM.Runtime.Translation.QingYi.dll 复制到 Linux 的独立 threshold-1 目录，其余文件从 linux-x64 的 release 目录复制。threshold_dev.py 在两台主机均核对 8 Mi 和 1 Mi 两档。Windows 额外用 `--explicit-budget` 在四个 CPU 许可下重跑，逐轮核对八路的许可峰值为 4、最终预留为 0。linux_reverse.py 对 Hy-MT3、IndexTranslate 使用 CPU 0–3，对 418M 使用另一组物理核 4–7。三份中译英测试均为独立验收。将 out/multilingual 的两个结果放在 encoder/quality，运行 `python benchmarks/Translation.Cpu/encoder/quality.py --case m2m100.zh-en.devtest`。把 out 其余内容放在 [linux](linux/) 下，再运行 reference/linux_audit.py 与 report.py。主机上另有数据库与业务进程，四核亲和性约束基准进程，其他服务仍由操作系统调度。
