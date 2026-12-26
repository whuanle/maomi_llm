# Small 检测和整页 OCR 第二轮实测

2026-12-26，Windows x64，i5-13600KF，.NET 11 Release，关闭分层编译。基线为 `e7c6d5e`。生产改动限于 Small 检测、与 Tiny 共用的固定形状卷积以及 Pleias 进程通信。Indra 保留原版。

[逐轮数据](pages.csv)含冷加载、首次调用、解码中位数、热态吞吐、P50/P95/P99、CPU、分配、采样工作集与输出摘要。[输入清单](inputs.sha256)对应模型及页面 manifest。每张图另由驱动校验 SHA-256。各测试分开启动进程，按 AB、BA、AB 顺序，每个指标独立取三轮中位数。机器同时在其他核执行测试，频率、共享缓存和内存带宽会变化。以下为同组比较，不能用绝对值直接与历史虚拟机结果换算。

## Small 和 Tiny 检测

除两行性能核对照使用 0、2、4、6 外，其余为四个能效核 16–19。每个会话独立加载，单会话用 Detect 并允许最多四个工作线程，二或四会话则每个调用 DetectSingleThread。每个会话先用首图预热一次。计时包含缩放、网络、提框及每组最多 16 张的并行调度，排除文件读取、解码和输出哈希。吞吐为所有成功页数除以累计计时墙钟，P95 为每张图调用的最近秩。每轮严格检查返回数量和逐页输出一致性。

| 模型和图片 | 会话 | 图/秒 A → B | 增幅 | P95 ms A → B | CPU ms/图 A → B |
|---|---:|---:|---:|---:|---:|
| Small RCTW-17 | 1 | 7.176 → 9.056 | +26.2% | 195.17 → 167.17 | 369.79 → 312.50 |
| Small RCTW-17 | 2 | 5.754 → 6.629 | +15.2% | 369.27 → 323.02 | 335.29 → 281.77 |
| Small RCTW-17 | 4 | 8.704 → 10.564 | +21.4% | 635.76 → 432.57 | 359.24 → 309.64 |
| Small Total-Text | 4 | 9.646 → 11.587 | +20.1% | 451.72 → 416.28 | 350.73 → 290.89 |
| Tiny RCTW-17 | 1 | 20.584 → 22.016 | +7.0% | 67.40 → 71.47 | 88.74 → 89.39 |
| Tiny RCTW-17 | 4 | 38.155 → 37.779 | -1.0% | 117.65 → 117.18 | 89.26 → 89.84 |
| Tiny P 核 | 1 | 84.986 → 86.619 | +1.9% | 14.99 → 13.93 | 34.11 → 33.85 |
| Tiny P 核 | 4 | 114.813 → 114.081 | -0.6% | 37.18 → 36.88 | 30.73 → 30.21 |

Small 使用 640×640、框平均分阈值 0.45，Tiny 为 0.4。Small 仅在 SHA-256 校验的 242 步图且 AVX2/FMA 可用时绑定。先为两层步长 2 卷积、五组逐点投影、十组门控投影和两层 7×7 逐通道卷积绑定专用内核（`c228aac`），再将 Tiny 的 16 通道金字塔检测头扩展到 Small 的 24 通道（`41d9077`）。权重与偏置打包合计 3,264,576 字节，预留 4 MiB。7 行环形缓冲复用垫边，按原顺序累加 49 项，滑窗仅合并近邻放大形成的重复窗口。其余尺寸和指令集沿用通用图。

- [基线插桩](layers.csv)按起止节点、算子、形状、平均微秒记录。16 张图中节点 234–235 约 15.21 ms，221 约 8.22 ms，8–9 约 8.18 ms。插桩仅用于定位，正式测量没有开启。
- 早期 `screen-v6/v7` 为 36 图筛选。`full-rctw/total` 是加检测头前的四会话，分别 +9.7% 和 +15.5%。`e-small-1` 首轮还受同核标量回归干扰，仅用于诊断。`screen-v8` 在 8、10 号核对比两代候选。表内同组使用 `final-*` 全新配对。Small 双会话追加两轮合并为五轮，Tiny 能效核追加三轮合并为六轮（`retry-*`），性能核 `p-*` 复测五轮。单独核对 120 张 RCTW-17 和 300 张 Total-Text，`proof8-*` 在逻辑核 10 以单线程再跑一次完整 Sigmoid，逐页 409,600 个 FP32 概率值的字节摘要和检测框、分数、顺序全部相同。该模式每图执行两次网络，不用于性能统计。未另算标注集 F1。
- 四会话 RCTW 第二轮 P95 从 702.12 增至 724.56 ms，三轮吞吐均提高，但延迟改善幅度不稳定。QuickStart 覆盖了 80/160 两种边长的末两个通道、随机逐项 FMA 参考、取消后复用、320px 回退及空页。Tiny 独立包在 Windows JIT 和指定本机指令集的 NativeAOT 下各对齐五张完整概率图。
- Tiny 单会话能效核 P95 在两组三轮中分别为 +40.7% 和 −6.1%，合计 +6.0% 超过 5% 门槛。性能核五轮为 −7.0%。因此对共享检测头的尾延迟保留风险提示，主线发布前需要独占机器复核。Small 双会话前三轮采样峰值增加 10.3%，五轮合计 增加 9.0%。

## Pleias 与 Indra

文档组为 100 张独立测试页。每个进程持有一个模型或持久 Python worker。Pleias 使用官方 2.1.1、Python 3.12、NumPy 1.26.4、OpenCV 4.11.0、ONNX Runtime 1.20.1。各轮热态整页耗时排除图像解码。CPU 和分配只统计 .NET 主进程。进程组峰值为每 50 ms 汇总 .NET 及子进程 RSS 的最大采样值，可能重复计算共享页或漏掉短峰值。

| 组别 | 页/秒 A → B | 增幅 | P95 ms A → B | 进程组 MiB A → B |
|---|---:|---:|---:|---:|
| Pleias 首版，4 线程 | 1.275 → 1.552 | +21.8% | 2016.38 → 1479.65 | 4582.70 → 2449.45 |
| Pleias 最终版，4 线程 | 3.627 → 4.748 | +30.9% | 743.26 → 492.21 | 3880.13 → 2403.90 |
| Indra，单核 | 2.447 → 2.285 | -6.6% | 1329.77 → 1412.40 | 523.41 → 769.14 |

Pleias 的配置沿用首行 JSON。单请求在同一串行锁内写入 UTF-8 元数据行和定长像素，Python 使用 readinto 读满，省去 Base64 与大字符串。`pleias100` 为能效核 16–19 的首版 `1850cae`，每页托管分配 89.57 → 4.34 MB，调用耗时减去 worker 自报时长的中位数 40.42 → 4.24 ms，含传输外的其他主机开销。随后 `678282f` 补足子进程只读请求头时的写入超时，释放 Python 上一帧引用。`final-pleias` 为该版本的性能核 0、2、4、6 同机对照。两组各自比基线，时间差不能直接归因于超时改动。

前两组按 Markdown 逐页核验。`proof-pleias-100` 另以 2 线程、逻辑核 10 和 11 跑一轮，核对模型名、页名、源尺寸、Markdown、完整 JSON Document，100 页全部一致。`pleias-1/2` 为同一对逻辑核的 12 页短测，吞吐分别 +3.0%、+21.8%，不作为尾延迟验收。模拟 worker 测试覆盖 1 MiB 含任意字节的带行填充图、模型报错后下一帧、只读头后停读、读完整帧后卡住、异常退出及重新创建实例。异常退出后需新建 reader。并发排队前仍会复制输入，未测多客户端堆积。

Indra 在逻辑核 10 用实际整页结果比较九点时序卷积和 Swish 向量化。结果一致，吞吐下降 6.6%，P95 增加 6.2%，撤回生产改动。只保留[实验补丁](indra.patch)，可在基线副本执行 `git apply benchmarks/OcrCpu/page-round2/indra.patch` 并重新构建。未分离定框裁剪、方向判定和识别耗时，未做分语言验收。

## 复跑

在仓库根目录运行。A 为独立基线工作树，预先复制本目录的 Pages.csproj 和 Program.cs 到 A 的同级路径。B 为当前集成工作树。Indra 仅在另一个独立基线副本应用上面的补丁，用其构建替换 B。先设置模型目录、三个 manifest 位置及含官方包的 Python 环境。使用新结果目录，依赖 psutil 6。

~~~powershell
$p = 'benchmarks/OcrCpu/page-round2'
$env:DOTNET_PROCESSOR_COUNT = 4
$env:PLEIAS_PYTHON = (Get-Command python).Source
dotnet build "$A/$p/Pages.csproj" -c Release -o artifacts/page-a
dotnet build "$p/Pages.csproj" -c Release -o artifacts/page-b
$pair = @('artifacts/page-a/Pages.dll','artifacts/page-b/Pages.dll')
foreach ($t in 1,2,4) {
    python -B "$p/compare.py" small $models $rctw @pair "artifacts/run-$t" --threads $t --cores 16 17 18 19 --count 120
    if ($LASTEXITCODE) { throw 'Small mismatch' }
}
python -B "$p/compare.py" small $models $total @pair artifacts/run-total --threads 4 --cores 16 17 18 19 --count 300
python -B "$p/compare.py" tiny $models $rctw @pair artifacts/run-tiny --threads 4 --cores 16 17 18 19 --count 120
python -B "$p/compare.py" pleias $models $pages @pair artifacts/run-pleias --threads 4 --cores 0 2 4 6
python -B "$p/compare.py" pleias-proof $models $pages @pair artifacts/proof-doc --threads 2 --cores 10 11 --rounds 1
$env:DOTNET_PROCESSOR_COUNT = 1
python -B "$p/compare.py" proof $models $rctw @pair artifacts/proof-r --cores 10 --count 120 --rounds 1
python -B "$p/compare.py" proof $models $total @pair artifacts/proof-t --cores 10 --count 300 --rounds 1
python -B "$p/compare.py" indra $models $pages artifacts/page-a/Pages.dll artifacts/indra-b/Pages.dll artifacts/run-indra --cores 10
python -B "$p/summarize.py" artifacts/run-1 artifacts/run-2 artifacts/run-4 artifacts/run-total artifacts/run-tiny artifacts/run-pleias artifacts/proof-doc artifacts/proof-r artifacts/proof-t artifacts/run-indra
~~~

汇总脚本在当前目录生成 pages.csv，先复核每轮原始 JSON 与 metrics.jsonl。原图、模型和逐页明文不入库。诊断时可用 `python -B "$p/profile.py" artifacts/profile-copy` 生成独立的插桩副本。
