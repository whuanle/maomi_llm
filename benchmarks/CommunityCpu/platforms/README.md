# AMD Linux、Windows NativeAOT 与社区复测

2026-12-27，基线为 `e95b784`。报告使用实际 CPU，逻辑核 0、2、4、6，.NET 11.0.0 Release。每个程序只加载一个模型，每轮换序、启动新进程，每列取三个轮次的中位数。每次进程测试计入 100 个请求，另有预热。吞吐按成功数除以墙钟时间，P95 使用最近秩，CPU 为进程 CPU 毫秒数除以请求数，峰值为工作集或 RSS。不同运行时的导入、加载和首次执行边界有差异。文件缓存可命中，未锁频。

[逐轮数据](rounds.csv) · [中位数与速率范围](medians.csv) · [构建和输入指纹](binaries.sha256) · [Windows 社区复测](recheck/pairs.csv)

## AMD Ryzen 7 8745H，Ubuntu 26.04 x64

旧版、新版、社区对照轮换。表内成对数值依次为新版 / 社区，前两列吞吐单位为条、张或页每秒。同一任务内使用相同的输入顺序、预处理、模型来源与精度配置。六款向量为单请求，Python ORT 1.32.0 使用相同 ONNX 导出和 FP32 池化参考。YOLOv8n 两端共用 Skia 输入和后处理，ORT .NET 1.23.2。Tiny 用四路独立请求，ORT 1.32.0 每路单线程。Marian 为 FP32 八路英译中，CTranslate2 4.9.3 单实例批量 8。

| 模型 | 旧版 | 新版 / 社区 | P95 ms | CPU ms/条 | 峰值 MiB |
|---|---:|---:|---:|---:|---:|
| 中文 BGE | 322.77 | 335.19 / 340.24 | 3.58 / 3.63 | 9.75 / 11.75 | 176 / 208 |
| MiniLM L6 | 484.57 | 524.78 / 604.23 | 2.49 / 2.02 | 5.44 / 6.63 | 160 / 212 |
| 英文 BGE | 212.56 | 219.16 / 234.08 | 5.98 / 4.98 | 13.87 / 17.11 | 241 / 253 |
| 多语 E5 | 186.90 | 203.99 / 250.94 | 6.76 / 4.79 | 13.65 / 15.95 | 375 / 1169 |
| E5 small v2 | 240.58 | 260.71 / 264.03 | 4.98 / 4.41 | 12.29 / 15.15 | 240 / 253 |
| GTE | 234.61 | 265.03 / 278.07 | 5.15 / 4.15 | 12.60 / 14.39 | 195 / 254 |
| Marian | 26.98 | 37.59 / 23.03 | 344 / 437 | 99.76 / 173.68 | 564 / 393 |
| YOLOv8n | 47.72 | 48.89 / 30.27 | 23.51 / 34.62 | 64.03 / 132.11 | 169 / 224 |
| Tiny 完整 JIT | 108.18 | 107.34 / 71.42 | 41.90 / 58.32 | 36.82 / 55.30 | 851 / 757 |

向量六款新版本比旧版快 3%–13%，每条 CPU 和峰值内存均低于 ORT，墙钟吞吐仍落后。Marian 开启 `FilteredAdapter` 后加载从 92 增至 389 ms，进程峰值比旧版增加 109 MiB。Tiny 默认编译单独配对，从 89.40 提至 98.84 页/s，完整 JIT 下下降 0.8%。检测只测预载张量到概率图。首次 Tiny 试跑的 Linux Python 峰值为空，补上 `ru_maxrss` 后整组复跑。Marian 预跑曾使用缺少精度后缀的文件名，正式运行核对 `BatchedAdapter` 与 `FilteredAdapter`。

- 1,800 次向量输出与旧版按位一致，分词长度、截断标记与维度一致。对照 ORT 最大分量绝对差 3.13×10⁻⁷。[逐轮检查](vectors.csv)
- Marian 三轮 300 次回放的译文、生成 ID、词元计数及上限标记与旧版、CT2 全部一致。[翻译检查](marian.csv)
- YOLOv8n 三轮 1,527 个框与旧版完全一致，与 ORT 按类别配对全匹配，最小 IoU 0.9999889。[检测框](yolo.csv)
- Tiny 另启进程输出 100 页共 40,960,000 个概率值。新版与旧版按位一致，与 ORT 在 0.2 阈值有 4 个像素判定不同。[全图差异](tiny.csv)

## Windows 11，i5-13600KF，NativeAOT

单条查询，FP32 累加，AVX2 NativeAOT。下表每组为新版 JIT / 新版 NativeAOT，AOT 用托管线程池。加载加首次调用先在每个进程内求和，再取三轮中位数，未含创建进程、会话和读取请求文件的耗时。每个测试进程先加载，再运行第一条预热文本，打包成本计入首次调用。

| 模型 | 加载加首调 ms | 热态条/s | 热态 P95 ms | 峰值 MiB |
|---|---:|---:|---:|---:|
| 中文 BGE | 234 / 22 | 345 / 345 | 3.56 / 3.49 | 154 / 126 |
| MiniLM L6 | 234 / 29 | 552 / 450 | 2.24 / 3.43 | 134 / 106 |
| 英文 BGE | 252 / 36 | 246 / 244 | 4.88 / 5.01 | 217 / 189 |
| 多语 E5 | 425 / 147 | 232 / 197 | 5.76 / 7.54 | 316 / 287 |
| E5 small v2 | 267 / 41 | 228 / 225 | 5.84 / 6.44 | 217 / 189 |
| GTE | 261 / 44 | 296 / 278 | 4.21 / 5.24 | 176 / 148 |

新版 NativeAOT 降低六款的加载加首次调用耗时和峰值工作集。MiniLM 与多语 E5 的热态吞吐分别比新版 JIT 低约 18% 和 15%。MiniLM 新版 AOT 也低于旧版 AOT 的 580 条/s。Windows 三组共 144 次向量计时，各轮向量与组内参考按位一致。旧版 JIT 对默认 AOT 的标签为 `windows`，旧版 AOT 两种线程池为 `pool`，新旧 JIT 与托管线程池 AOT 为 `candidate`。不同实验的对照按组内配对解读。

## 复跑步骤

在两个源码目录使用同一套 SDK 和模型。旧目录为 `e95b784`，新版含本轮三类代码。先按 [CommunityCpu](../README.md) 准备旧版的输入、脚本依赖、命令记录与模型输出。以下均从新版仓库根目录运行，示例假设 Windows PowerShell 7。各次重建使用全新的 CPU_LAB。默认路径及 CPython 依赖见脚本。旧版项目的构建参数使用同一套配置。

~~~powershell
$old = "G:/path/to/e95b784"
$env:CPU_LAB = "G:/community-cpu-1227"
$p = "$env:CPU_LAB/p2"
$r = "benchmarks/CommunityCpu/platforms"
$jit = @("-c", "Release", "-f", "net11.0", "-p:NuGetAudit=false", "-m:2")
$aot = @("-r", "win-x64", "-p:Candidate=true", "-p:PublishAot=true", "-p:IlcInstructionSet=avx2", "-p:OS=Windows_NT")
dotnet publish "$old/benchmarks/Embedding.Cpu" @jit @aot -o "$p/avx2"
dotnet publish "$old/benchmarks/Embedding.Cpu" @jit @aot -p:UseWindowsThreadPool=false -o "$p/managed"
dotnet publish benchmarks/Embedding.Cpu @jit @aot -p:UseWindowsThreadPool=false -o "$p/new-managed"
dotnet build benchmarks/Embedding.Cpu @jit -p:Candidate=true -o "$p/new-jit"
dotnet build benchmarks/VisionCpu @jit -p:IsPackable=false -o "$p/win-vision"
dotnet build benchmarks/OcrCpu/Runner @jit -p:IsPackable=false -o "$p/win-ocr"
python -B "$r/windows.py"
python -B "$r/windows.py" pool
python -B "$r/windows.py" candidate
python -B "$r/recheck.py"
python -B "$r/verify_recheck.py"
~~~

Linux 运行器采用自包含发布。将 `binaries.sha256` 中 wheels 对应的 Linux x64、CPython 3.12 安装包放到 `$p/wheels` 或 `G:/mt-lab/linux/wheels`。翻译模型与词表文件来自 [round10](../../Translation.Cpu/round10/README.md)。打包脚本将新旧运行器的差异 DLL 与基线一起保存，由 setup 补齐相同文件。现场运行先传基线再校验差异文件，指纹脚本也支持读取现场的 delta 清单。

~~~powershell
$linux = @("-r", "linux-x64", "--self-contained", "true")
dotnet publish "$old/benchmarks/Embedding.Cpu" @jit @linux -p:Candidate=true -o "$p/linux-embed"
dotnet publish "$old/benchmarks/Translation.Cpu/Runner" @jit @linux -p:BatchedM2M=true -p:BatchedMarian=true -p:PackedMarian=true -p:PackedM2M=true -o "$p/linux-mt"
dotnet publish "$old/benchmarks/VisionCpu" @jit @linux -p:IsPackable=false -o "$p/linux-vision"
dotnet publish "$old/benchmarks/OcrCpu/Runner" @jit @linux -p:IsPackable=false -o "$p/linux-ocr"
dotnet publish benchmarks/Embedding.Cpu @jit @linux -p:Candidate=true -o "$p/new-embed"
dotnet publish benchmarks/VisionCpu @jit @linux -p:IsPackable=false -o "$p/new-vision"
dotnet publish benchmarks/OcrCpu/Runner @jit @linux -p:IsPackable=false -o "$p/new-ocr"
python -B benchmarks/Translation.Cpu/round10/replay.py "$p/filtered" --mode build
python -B "$r/stage.py" --filtered "$p/filtered/bin"
python -B "$r/stage_det.py"
python -B "$r/receipts.py"
~~~

将两个 tar、linux.py 和 linux_det.py 放到 Linux 的同一个空目录，确认 0、2、4、6 是四个独立可用核心。在该目录执行以下命令。

~~~bash
tar -xf linux.tar
tar -xf det.tar
sha256sum --quiet -c files.sha256
sha256sum --quiet -c det.sha256
python3.12 -B linux.py --setup
python3.12 -B linux.py --candidate candidate --out paired
python3.12 -B linux_det.py
~~~

把 paired、detected 两个结果目录复制回 `$p`，在 Windows 运行 `python -B "$r/audit.py"`。正式跨平台汇总共 231 次计时、23,100 条样本，含重复重放。Windows 社区复测在独立目录，共 222 次计时、18,528 条样本，另有 3 个翻译模型各 9 次计时见 round10。
