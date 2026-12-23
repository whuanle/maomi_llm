# 决策模型 CPU 单请求延迟 · 2026-12-21

[Verdict、Watt 与 JevOS Q4 的四核并发优化复测](CONCURRENCY-OPTIMIZED.md) · [前后对照](concurrency-optimized.csv)

[多用户 HTTP 并发、CPU 限额和排队实测](CONCURRENCY.md) · [各配置汇总](concurrency.csv)

[JevOS Q8_0 的 INT8 激活、预打包与五个模型包回归](COMMUNITY-100-Q8-INT8.md) · [300 次逐请求数据](community-100-q8-int8.csv)

[JevOS v4 Q4_K_M 启用 INT8 激活后的 100 题复测与精度验证](COMMUNITY-100-Q4-INT8.md)

新测量在计时前读取权重并记录 SHA-256。JevOS 对照脚本会核对 GGUF 路径和摘要。历史 JSON 缺少摘要时，请用当前工具重新测量双方。

[五个模型包独立调度后的 100 题复测](COMMUNITY-100-SPLIT.md)

[100 题长输入优化复测](COMMUNITY-100-TUNED.md) · [优化后逐题数据](community-100-tuned.csv)

[100 道社区决策题的分长度对照与瓶颈分析](COMMUNITY-100.md) · [逐题数据](community-100.csv)

[2026-12-22 第二轮优化与新题复测](RESULTS-2026-12-22.md)

这台 i5-13600KF 上，旧版默认入口的主要开销来自 CPU 调度和并行度。单独控制变量的 JevOS v4 Q8 实验中，保留默认 JIT，只把执行位置从系统自由调度改为固定性能核，单线程 P50 从 707.08 降到 266.82 ms，四线程从 252.48 降到 78.07 ms。固定四个性能核后，新内核和包内执行优化又把同条件基线的 75.61 降到 63.69 ms。默认入口的总提升同时包含线程预算、选核和计算优化。

## 同核对照

单位为 ms，均为预热后的 P50。旧版是改动前冻结的工作区源码，基于 `47ab2cc`，使用同一个测量程序。降幅为 `100 × (1 − 新版 / 参考)`，负数表示新版更慢。JevOS 参考为 llama.cpp，两个编码器参考为 PyTorch。Verdict 主表采用三条文本合批的较快实现。

| 模型 | 单核旧版 | 单核新版 | 单核参考 | 降幅 | 四核旧版 | 四核新版 | 四核参考 | 降幅 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| JevOS v4 Q8_0 | 267.55 | 225.46 | 270.61 | 16.69% | 75.61 | 63.69 | 81.80 | 22.14% |
| JevOS v5 Q8_0 | 267.55 | 223.02 | 265.82 | 16.10% | 74.57 | 64.62 | 80.17 | 19.40% |
| JevOS v4 Q4_K_M | 276.96 | 219.87 | 189.24 | −16.19% | 76.84 | 62.90 | 60.63 | −3.75% |
| Verdict Small 合批 | 38.24 | 21.25 | 21.14 | −0.56% | 31.23 | 11.44 | 13.83 | 17.29% |
| Watt Flash 0.1 | 41.55 | 25.56 | 30.54 | 16.30% | 25.79 | 11.06 | 20.66 | 46.45% |

- 相对目标为单核低 10%、四核低 20%。按进程中位数，v4 Q8 和 Watt 两项达标。v5 Q8 四核还差 0.60 个百分点。Verdict 的原始逐条编码参考为 34.18 / 26.10 ms，新版分别低 37.82% / 56.17%。合批参考与 Maomi 都在一次请求内处理一条证据和两个候选项。
- v4 Q8 的 llama.cpp 四核三次 P50 为 78.85、150.78、81.80 ms，保留全部结果。对最快一次，Maomi 低 19.22%。Watt 的 PyTorch 四核为 16.06、20.66、21.98 ms，Verdict 合批为 13.83、11.48、17.69 ms。进程间有波动，接近目标线的结果需结合这些数值判断。
- 四核阶段 / 冲刺目标分别为 Q8 65 / 50、Q4 48 / 35、Verdict 25 / 15、Watt 12 / 8 ms。两个 Q8 和 Watt 达到阶段值，Verdict 达到冲刺值。Q4 从 76.84 降到 62.90 ms，仍距阶段值 14.90 ms。Q4 多行投影仍将权重解码成 FP32 面板，再走与 Q8 相同的浮点投影。权重压缩节省了内存，浮点乘加量仍然相近。单行解码的额外暂存实验未带来稳定收益。

## 默认入口、尾延迟与资源

默认入口直接调用各包 `Load`，JevOS 使用 `Run`，Verdict 和 Watt 使用 `Choose`。保留默认分层 JIT 和进程亲和性。下表时间单位为 ms。最后三列取固定四核第一进程，CPU 时间是进程各线程的累计值，分配是整个测量区间托管分配量除以请求数，包含记录结果的开销。峰值工作集包含加载、预热和文件映射驻留页。

| 模型 | 默认旧 P50 | 默认新 P50 | 默认新 P95 | 固定四核新 P95 | CPU ms/次 | 托管 B/次 | 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| JevOS v4 Q8 | 706.53 | 66.45 | 110.72 | 76.21 | 230.21 | 618758 | 597.0 |
| JevOS v5 Q8 | 718.52 | 69.86 | 105.46 | 78.02 | 235.94 | 618758 | 596.9 |
| JevOS v4 Q4 | 731.92 | 77.84 | 126.24 | 74.98 | 224.48 | 618758 | 383.7 |
| Verdict Small | 93.10 | 14.17 | 20.08 | 15.22 | 27.08 | 10705 | 232.7 |
| Watt Flash 0.1 | 96.69 | 16.12 | 27.39 | 12.50 | 32.81 | 332448 | 342.9 |

各模型包的 `CreateEngineOptions()` 将默认 CPU 并行预算从 1 调至 `Math.Min(4, Environment.ProcessorCount)`。需要串行时可在模型加载器传入 `CreateEngineOptions() with { MaxCpuConcurrency = 1 }`。Windows 11 混合核心上，同步计算期间临时为工作线程选择性能核，退出时恢复。遇到已有 CPU 集、进程亲和性限制、多处理器组或已分配的 CPU 集时跳过。其他平台使用系统调度。

## 早期基准的实现范围

- JevOS 在 v4 和 v5 现有源码链接范围内优化 Q4_K、Q6_K 和 Q8_0 解码、Half 转换、SiLU、RoPE、RMS 缩放、内存对齐和投影并行阈值。翻译包也会编译的量化源码使用 `JEVOS_V4` 或 `JEVOS_V5` 限定新增路径。
- Verdict 将完整序列拼入最多 512 行的投影，保留各自的位置、注意力边界、池化和分块聚合。包内实现 3×4 FMA 投影、融合残差 LayerNorm 和并行 GELU。
- Watt 复用 BF16 解码面板，使用包内 3×4 FMA 投影、融合门控 GELU 和向量化 LayerNorm。六个注意力头分三组复用已结束使用的缓冲区，保留掩码和位置语义。
- 共享 Runtime、Decision.Common、ModelKernels 分别与开工快照核对 72、10、9 个文件，内容一致。三个引用量化源码的翻译包通过 .NET 11 构建。

## 样本、计时与正确性

Windows x64，Core i5-13600KF，14 个物理核、20 个逻辑处理器，.NET SDK 11.0.100 Release。固定组将进程限制在逻辑 CPU 2 或 2、4、6、8，对应不同物理性能核，并设 `DOTNET_TieredCompilation=0`。各引擎串行测量，模型常驻，加载和两道独立预热题均在计时区间外。

[题库](pool.jsonl)含 44 条客服文本。种子 3572869397 分层抽取 [10 道题](questions.json)，证据和问题均不重复，中英文各五道，预期是和否各五道。按同一组随机顺序测三轮，每轮每题一次。JevOS 输入为 23–34 tokens，Verdict 三条文本合计 35–52，Watt 为 23–30。这里只测短输入单请求。

每个进程内对每种配置的 30 次测量取中位数和第 29 个顺序统计量作为 P50、P95，再分别取各进程统计值的中位数。Maomi 旧版各一进程，新版四核三进程、单核和默认各一进程。llama.cpp 单核两进程、四核三进程。PyTorch 三进程，每进程依次执行各配置。共 450 条旧版、750 条新版、450 条 llama.cpp 和 540 条 PyTorch 记录。[精确汇总](summary.jsonl)中的 `threads=0` 表示默认入口，`ref50` 为原始对照，Verdict 的 `batch50` 为主表合批对照。

- Maomi 包含分词、调度、推理和结果读取。llama.cpp b11239（66e665c42）使用同一 GGUF，CPU 模式，`-t` 和 `-tb` 同步设置，逐题核对 token ID，限定一个 0/1 输出，检查每次 `cache_n=0`。采用服务端 `prompt_ms`，省去分词和 HTTP 往返。PyTorch 2.6.0+cpu 使用相同 Safetensors，FP32 推理并计入分词，Watt 使用上游布局和温度校准，候选顺序为 No、Yes。
- 逐题比较新版与旧版、单核与四核、默认入口和重复进程，概率最大差为 0。50 组模型与问题组合全部与对应参考分类一致。直接对 llama.cpp 的最大概率差按 v4 Q8、v5 Q8、v4 Q4 依次为 0.0020541、0.0010222、0.0054113。对照人工标签，三个 JevOS 各 10/10，Verdict 5/10，Watt 9/10。样本量仅适合延迟复测。
- 独立数值测试使用原有阈值，logit 0.01、概率 0.002、隐藏层 0.003、余弦相似度至少 0.99999。下表的独立参考与上述直接引擎对照使用不同数据和参考实现。

| 模型 | 独立样例 | 最大 logit 误差 | 最大概率误差 |
|---|---:|---:|---:|
| v4 Q8 | 161 | 1.74046e−5 | 3.65979e−6 |
| v5 Q8 | 161 | 1.43647e−5 | 3.37275e−6 |
| v4 Q4 | 161 | 1.20252e−5 | 2.97028e−6 |
| Verdict | 61 | 7.62939e−6 | 1.16366e−6 |
| Watt | 61 | 3.81470e−6 | 5.41274e−7 |

四个模型项目通过 .NET 8–11 构建，Windows x64 AVX2 NativeAOT 通过相关数值和入口套件。Release 回归覆盖并发预算、取消、超时、队列恢复、资源归零、分词、前缀、批量、标量及禁用 FMA 路径。两个编码器验证了 Safetensors 和 GGUF，包含 Verdict 长文本分块和 Watt 8192 tokens。工作线程 CPU 集的嵌套、取消、宿主覆盖和恢复通过 100 次并行检查。

原版及新版 CPU 测试进程均偶发记录额外分配。仅在 `Maomi.LLM.WattFlash.Cpu.Tests` 可执行项目关闭并发 GC 后，原有零分配断言连续通过 12 次。模型运行和本基准沿用正常 GC 配置。本次验证范围为 Windows 上的相关项目，未执行 Linux 实机和全解决方案构建。

## 复测

JevOS 各量化版本独立加载。用 `measure.py --models` 选择一个或多个模型。`q4-int8` 使用与 `q4` 相同的权重和 llama.cpp 参考，需显式选择。

| 代号 | 目录 ID | 运行包 |
|---|---|---|
| `v4` | `jevos-v4` | `Maomi.LLM.Runtime.Jev.JevOS` |
| `q4` | `jevos-v4-q4` | `Maomi.LLM.Runtime.Jev.JevOS.Q4` |
| `q4-int8` | `jevos-v4-q4` | `Maomi.LLM.Runtime.Jev.JevOS.Q4` 启用 INT8 激活 |
| `v5` | `jevos-v5` | `Maomi.LLM.Runtime.Jev.JevOS.V5` |

基准权重目录中，v4 的 Q4_K_M 和 Q8_0 文件都放在 `jevos-v4/` 下。生成社区题单时，`lengths` 统一使用 v4 Q8_0 分词划分长度区间。实际测量时各包独立构造提示并记录 token ID。复现 100 题测量见[社区题单与命令](COMMUNITY-100.md)。

从仓库根目录运行。需要 .NET 11、Python 和 psutil 6.0.0，编码器参考环境还使用 torch 2.6.0+cpu、transformers 5.26.0、tokenizers 0.23.3 及上游 `watt_flash` 源码。调整本机路径和 CPU 编号，保留编码器权重目录中的配置、分词器等配套文件。首次运行应先生成 Maomi 结果，llama 驱动会读取其中的完整提示和 token ID。

```powershell
$bench = 'benchmarks/Maomi.LLM.Decision.Latency'
$weights = 'G:/models/maomi-bench'
$out = 'artifacts/decision-repro'
$server = 'artifacts/jevos-reference/llama/llama-server.exe'
$torchPython = 'artifacts/community-reference/venv/Scripts/python.exe'
$vendor = 'artifacts/jevos-inference-migration/20261209-model-expansion-01a25920/reference_vendor'
dotnet build $bench -c Release --artifacts-path artifacts/decision-build -p:NuGetAudit=false -p:MaomiTargetFrameworks=net11.0 -v:q
$dll = 'artifacts/decision-build/bin/Maomi.LLM.Decision.Latency/release/Maomi.LLM.Decision.Latency.dll'
python "$bench/sample.py" "$out/questions.json" --seed 3572869397
python "$bench/measure.py" $dll $weights $out --questions "$out/questions.json" --cpus 2 4 6 8
python "$bench/llama.py" $server $weights $out --questions "$out/questions.json" --cpus 2 4 6 8
& $torchPython "$bench/encoders.py" $vendor $weights $out --questions "$out/questions.json" --cpus 2 4 6 8
python "$bench/report.py" $out --questions "$out/questions.json"
```

省略 `--seed` 可重新随机抽题。多进程复测时保留同一个题单，另选两个输出目录，为 `measure.py` 和 `llama.py` 添加 `--threads 4`，再运行编码器驱动。要复现两次单核 llama 测量，第二个目录也要运行单核 Maomi 和 llama。原始记录按以下命令汇总，`--references` 仅读取 llama 和 torch 文件。

```powershell
$r = 'artifacts/decision-opt-1221'
python "$bench/report.py" "$r/final-results" --baseline "$r/before" --repeat "$r/final-results-b" "$r/final-results-c" --references "$r/before" "$r/after" "$r/repeat"
```

| 权重相对路径 | SHA-256 |
|---|---|
| jevos-v4/jevos-v4-q8_0.gguf | `7fbb74c20533447d9d01a6642315badf112229551eb48192ff7047e64e5cc76c` |
| jevos-v5/jevos-v5-q8_0.gguf | `f20f77d2d49c8863fe23a04c1bd237139182bdc97bd2dfc2275f48ad5e4091fa` |
| jevos-v4/jevos-v4-q4_k_m.gguf | `6303272b640dfd97f37b2a204ead7915cc799b09de18a6a9d1c7659c94ce53a0` |
| verdict-small/model.safetensors | `4643c01c30c43c4ee8e1772c3b2c80d82132c96f1fefb2c4b81d96d06809da22` |
| watt-flash-0.1/model.safetensors | `099e611bd27c9542732b89be47bcace54964c00d9c7161ebccb061648c9780bf` |
