# 第五轮 CPU 向量推理对照

2026 年 12 月 27 日。Windows 和 AMD Linux 各测六款模型、单请求和四路并发。每个进程加载一个模型。在 24 组短查询中，Maomi NativeAOT 的吞吐、CPU 时间、峰值内存和三种启动时间全部领先，P95 领先 23 组。逐轮吞吐领先 140/144 次。

相对同组最好的社区引擎，NativeAOT 吞吐提高 27.44%，每条 CPU 时间减少 21.32%，P95 降低 20.82%，峰值内存减少 36.90%。从模型加载开始到返回第一个向量的时间减少 80.83%。这些百分比先对每组的六轮中位数求比值，再对 24 个比值取中位数。

| 构建 | 吞吐领先 | P95 更低 | CPU 更少 | 峰值更小 | 加载到首条更快 | 引擎到首条更快 | 进程到首条更快 | 全部领先 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 旧版 JIT | 24 | 24 | 24 | 22 | 9 | 22 | 24 | 7 |
| 新版 JIT | 24 | 23 | 24 | 23 | 10 | 24 | 24 | 9 |
| 混合预编译 | 24 | 22 | 24 | 24 | 22 | 24 | 24 | 20 |
| NativeAOT | 24 | 23 | 24 | 24 | 24 | 24 | 24 | 23 |

[六轮中位数](medians.csv) · [每项对照引擎、比值与胜次](pairs.csv) · [逐轮数据](rounds.csv) · [向量校验](vectors.csv) · [构建指纹](binaries.sha256)

## 运行时改动与发布方式分别带来多少收益

旧版为 `27ebf8f`，新版为 `b9ef7a2`，两者使用同一版测试程序。JIT 对照统一开启 .NET 自带的 ReadyToRun 代码，关闭分层编译。[第四轮](../round4/README.md)关闭了 ReadyToRun 且在 Maomi 端漏计了会话创建，本轮重跑旧版作为基线。

- **运行时代码**。WordPiece 用每词两个 16 位槽位代替排序索引，直接验证权重形状。BERT 和 MiniLM 在输入嵌入阶段复用 Q/K 缓冲区，BERT 新增 192 词元的工作区档位。打包计算在等待辅助线程结束时先进行有上限的短自旋。同配置 JIT 比旧版吞吐提高 3.19%，加载到首条缩短 5.73%，峰值降低 1.25%。17 组吞吐提高，其余 7 组下降，最大降幅为 Windows 四路多语 E5 的 2.9%。
- **混合预编译**。使用 `PublishReadyToRun=true` 和基准项目的 `PrecompileHost=true`，预编译宿主和基础运行库，保留模型内核的 JIT。相对新版 JIT，加载到首条缩短 27.94%，吞吐下降 0.14%。Windows 中文 BGE 单请求和四路的加载到首条仍分别落后 7.48 和 5.45 ms。AMD 四路 MiniLM 和 Windows 四路多语 E5 的 P95 仍较高。
- **NativeAOT**。按目标处理器编译，较新版 JIT 的加载到首条缩短 81.34%，峰值降低 17.31%，吞吐提高 1.26%。6 组吞吐低于新版 JIT，最大差距约 2.6%。这组结果依赖发布配置。应用仅升级运行库时，参考同配置的 JIT 对照。

Windows 单请求 MiniLM 同配置 JIT 从 779.63 提高到 832.22 条/s，P95 从 1.89 降至 1.70 ms。英文 BGE 从 307.49 提高到 320.61 条/s。AMD Linux 四路英文 BGE 峰值从旧版 264.01 降至 JIT 252.98 MiB，仍高于 ORT 的 251.37 MiB。混合预编译和 NativeAOT 分别降到 248.54 和 212.37 MiB。

## AMD Linux 四路 MiniLM 的尾延迟

每进程 100 条的主测试中，NativeAOT 六轮吞吐都领先，P95 仅三轮领先。额外将同一批查询按原顺序重复十次，每进程连续处理 1,000 条，保留原来的 10 条预热。加长后 NativeAOT 的吞吐和 P95 均领先六轮。两组独立统计，短测中出现的尾延迟仍待改善。

| 每进程请求数 | 引擎 | 吞吐 条/s | P95 ms | CPU ms/条 | 峰值 MiB |
|---:|---|---:|---:|---:|---:|
| 100 | 旧版 JIT | 1279.08 | 4.25 | 2.96 | 181.78 |
| 100 | 新版 JIT | 1260.72 | 4.86 | 2.94 | 171.30 |
| 100 | 混合预编译 | 1193.69 | 6.12 | 2.91 | 167.66 |
| 100 | NativeAOT | 1274.14 | 4.95 | 2.83 | 132.66 |
| 100 | ORT | 1142.53 | 4.61 | 3.30 | 210.34 |
| 1000 | 旧版 JIT | 1377.21 | 4.01 | 2.89 | 186.86 |
| 1000 | 新版 JIT | 1406.36 | 4.02 | 2.80 | 179.07 |
| 1000 | 混合预编译 | 1397.25 | 3.96 | 2.83 | 173.99 |
| 1000 | NativeAOT | 1426.41 | 3.91 | 2.77 | 139.04 |
| 1000 | ORT | 1164.53 | 4.68 | 3.28 | 210.54 |

[加长回放中位数](sustained-medians.csv) · [逐轮计时](sustained-rounds.csv) · [比值与胜次](sustained-pairs.csv) · [向量校验](sustained-vectors.csv)

## 测试口径

- Windows 11 使用 i5-13600KF，Ubuntu 26.04 使用 Ryzen 7 8745H。两台机器均绑定逻辑处理器 0、2、4、6 所在的四个物理核心。单请求可以用四核，四路并发共享一个模型和四核预算。Maomi 加载 Safetensors，启用 FP32 累加和权重打包。社区使用对应的 FP32 ONNX 图。两平台运行 ONNX Runtime 1.32.0，Windows 加测 OpenVINO 2026.5.1。ORT 单请求使用四个算子线程，四路每路一个。OpenVINO 总线程数为四，流数等于并发数。
- **加载到首条**（`model_ms`）包括加载模型、创建全部会话和第一次推理。首次推理包含首次使用的权重打包和即时编译。社区端构造分词器和推理会话的时间都在加载列，单独的会话列留空。
- **引擎到首条**（`engine_ms`）再计入 Maomi 构造适配器和加载器，或 Python 导入 ORT / OpenVINO 的耗时。前两项均逐轮相加后取中位数，排除读取测试输入和独立的内存探针。
- **进程到首条**（`launch_ms`）从父进程调用子进程前开始，到子进程获得第一个向量时结束。按同机 UTC 时钟计算，含运行时启动、输入文件解析和探针，社区端还包含 Python、NumPy、tokenizers 的启动成本。比较原生客户端时可参考加载到首条。每轮使用新进程并复用系统文件缓存，磁盘冷读性能尚未验证。
- 每进程首次请求使用第一条预热文本，随后预热九条，再计时 100 条 MLQA 查询。两平台的 18 份输入按行统一换行符后 SHA-256 一致。每组三种输入顺序依次轮换引擎顺序，再反向重放一次。吞吐为计时条数除以整轮墙钟秒数。P95 用调用开始到结束的时间按最近秩计算，含分词、编码和向量输出。CPU 为计时区间进程累计 CPU 毫秒除以请求数。峰值为截至计时结束的进程峰值工作集或 RSS，包含宿主和引擎。
- 主测试 792 个进程，79,200 条计时请求。加长测试 102 个进程，102,000 条计时请求。三种新版构建合计校验 97,686 条首条和计时向量，全部与同平台旧版逐位一致。逐条核对词元数、维度、截断标志和计时输入顺序。社区最大分量绝对误差为 3.43×10⁻⁷。
- 两平台六款模型各做 92 条边界测试，覆盖 192 档附近、截断拒绝、组合字符、韩文和 CJK，各构建均与本平台旧版一致。Windows 的 .NET 8、9、10、11 各通过 417,360 次打包内核数值对照，另通过 8 项分词与模型测试、CPU 内核、Safetensors/GGUF 单条与批量、模型族质量与生命周期测试。

### 计时精度与预热差异

Windows 进程 CPU 时间按 15.625 ms 跳变。100 条时折合 0.15625 ms/条，432 轮中 54 轮的 CPU 时间除以墙钟时间超过 4，最高 4.32。该估算值受计时精度影响。四路时 Maomi 轮流串行预热会话，社区端通过线程池预热。吞吐含线程分派，Maomi 在记录完成时间时还需进入锁，Python 在推理返回后立即记时。短测中约 1% 的变化可能受调度影响。

Windows 另做 MiniLM 每轮 1,000 条的对照，将 CPU 计时刻度摊至 0.015625 ms/条。单请求下 NativeAOT、ORT、OpenVINO 分别为 905.13、634.74、510.38 条/s。四路下分别为 1336.61、1097.44、900.38 条/s，每条 CPU 分别为 2.93、3.42、4.20 ms。两个场景中 NativeAOT 的逐轮吞吐均领先 6/6。

## 24 组 NativeAOT 对照

每格为 Maomi NativeAOT / 同项最好的社区中位数。Windows 单请求的中英文 BGE、E5 small v2、GTE small 的 CPU 时间采用 OpenVINO。其余表格对照值均来自 ORT。

### Windows 单请求

| 模型 | 吞吐 条/s | P95 ms | CPU ms/条 | 峰值 MiB | 加载到首条 ms | 进程到首条 ms |
|---|---:|---:|---:|---:|---:|---:|
| 中文 BGE | 445.18 / 344.58 | 2.85 / 3.63 | 8.67 / 11.64 | 117.63 / 201.01 | 18.50 / 95.91 | 74.23 / 381.92 |
| MiniLM L6 | 843.03 / 606.25 | 1.68 / 2.17 | 4.53 / 6.56 | 106.84 / 204.14 | 19.18 / 114.62 | 62.89 / 406.41 |
| 英文 BGE | 322.65 / 233.13 | 3.86 / 5.14 | 11.25 / 15.23 | 186.54 / 245.90 | 31.95 / 145.47 | 111.08 / 412.01 |
| 多语 E5 | 328.13 / 252.18 | 4.02 / 5.10 | 11.33 / 14.53 | 285.09 / 1132.91 | 149.09 / 782.15 | 200.75 / 1042.96 |
| E5 small v2 | 408.87 / 273.65 | 3.11 / 4.48 | 9.45 / 13.20 | 186.32 / 245.76 | 30.97 / 155.17 | 69.28 / 429.19 |
| GTE small | 412.88 / 290.59 | 3.19 / 4.30 | 9.22 / 12.89 | 145.44 / 245.89 | 36.20 / 149.38 | 88.12 / 419.42 |

### Windows 四路查询

| 模型 | 吞吐 条/s | P95 ms | CPU ms/条 | 峰值 MiB | 加载到首条 ms | 进程到首条 ms |
|---|---:|---:|---:|---:|---:|---:|
| 中文 BGE | 601.70 / 478.74 | 8.31 / 10.51 | 6.56 / 7.97 | 124.17 / 199.74 | 19.13 / 98.42 | 66.07 / 364.36 |
| MiniLM L6 | 1232.35 / 1028.50 | 4.25 / 4.85 | 3.05 / 3.59 | 113.75 / 202.80 | 19.37 / 111.32 | 90.35 / 383.18 |
| 英文 BGE | 465.05 / 392.89 | 10.75 / 12.73 | 8.28 / 9.84 | 195.09 / 244.59 | 31.52 / 153.28 | 69.66 / 405.02 |
| 多语 E5 | 487.51 / 425.00 | 11.31 / 11.53 | 7.73 / 8.67 | 285.15 / 1131.51 | 146.11 / 732.18 | 196.15 / 1007.78 |
| E5 small v2 | 554.34 / 459.76 | 9.54 / 11.00 | 6.80 / 8.52 | 189.45 / 244.60 | 32.08 / 153.15 | 78.84 / 440.75 |
| GTE small | 592.91 / 493.84 | 9.08 / 10.17 | 6.41 / 7.73 | 148.46 / 244.54 | 37.11 / 153.12 | 86.22 / 401.24 |

### AMD Linux 单请求

| 模型 | 吞吐 条/s | P95 ms | CPU ms/条 | 峰值 MiB | 加载到首条 ms | 进程到首条 ms |
|---|---:|---:|---:|---:|---:|---:|
| 中文 BGE | 438.93 / 322.00 | 2.94 / 3.83 | 8.83 / 12.43 | 131.11 / 207.33 | 17.71 / 134.93 | 22.37 / 342.76 |
| MiniLM L6 | 885.88 / 569.31 | 1.57 / 2.07 | 4.14 / 7.04 | 124.37 / 210.44 | 18.78 / 142.33 | 23.99 / 350.12 |
| 英文 BGE | 352.71 / 229.29 | 3.57 / 5.03 | 10.82 / 17.44 | 203.88 / 251.50 | 28.84 / 194.06 | 34.01 / 402.41 |
| 多语 E5 | 331.59 / 246.50 | 3.88 / 4.86 | 11.32 / 16.20 | 319.16 / 1169.05 | 182.85 / 1055.09 | 187.96 / 1257.66 |
| E5 small v2 | 409.11 / 259.43 | 2.96 / 4.54 | 9.53 / 15.41 | 203.61 / 251.55 | 27.97 / 191.42 | 33.00 / 398.44 |
| GTE small | 416.13 / 267.32 | 2.96 / 4.27 | 9.10 / 14.94 | 158.83 / 251.61 | 44.05 / 191.86 | 49.17 / 399.76 |

### AMD Linux 四路查询

| 模型 | 吞吐 条/s | P95 ms | CPU ms/条 | 峰值 MiB | 加载到首条 ms | 进程到首条 ms |
|---|---:|---:|---:|---:|---:|---:|
| 中文 BGE | 604.31 / 481.30 | 8.55 / 10.78 | 6.45 / 8.12 | 137.70 / 206.97 | 19.07 / 139.03 | 24.24 / 348.87 |
| MiniLM L6 | 1274.14 / 1142.53 | 4.95 / 4.61 | 2.83 / 3.30 | 132.66 / 210.34 | 19.11 / 141.19 | 24.55 / 347.80 |
| 英文 BGE | 491.54 / 421.16 | 10.96 / 11.88 | 7.85 / 9.12 | 212.37 / 251.37 | 29.18 / 198.02 | 34.44 / 405.45 |
| 多语 E5 | 530.38 / 481.25 | 10.78 / 11.01 | 7.40 / 7.98 | 319.17 / 1168.70 | 208.99 / 1057.20 | 214.16 / 1266.42 |
| E5 small v2 | 615.63 / 514.23 | 8.59 / 10.33 | 6.40 / 7.33 | 206.82 / 252.78 | 29.51 / 193.19 | 34.71 / 402.55 |
| GTE small | 652.60 / 555.53 | 8.07 / 9.46 | 6.03 / 6.84 | 161.87 / 251.35 | 44.52 / 192.73 | 49.51 / 401.85 |

## 复现

按[首次对照](../README.md)准备 Windows 的 MLQA、模型、Python 环境及每个模型 `query1`、`query4` 下的三份 `maomi-N/input.tsv`。沿用[平台测试](../platforms/README.md)的 Linux 归档。每次重建使用新的结果目录，重放脚本在同一目录下只复用命令和输入、程序指纹一致的完成记录。主测试和 Linux 加长回放的指纹在测试后核对，Windows 加长回放开始逐进程记录指纹。

Windows 构建使用 .NET 11.0.100 SDK，托管运行库为 11.0.0。下面的 `$old` 是单独检出 `27ebf8f` 的临时工作树。将本轮的驱动和项目文件复制到该工作树，保留旧版运行时代码。

~~~powershell
$r = "G:/community-cpu-1227/r5"
$old = "G:/maomi-1227e-old"
git worktree add --detach $old 27ebf8f
Copy-Item benchmarks/Embedding.Cpu/Program.cs,benchmarks/Embedding.Cpu/Embedding.Cpu.csproj "$old/benchmarks/Embedding.Cpu/"
$common = @("-c", "Release", "-f", "net11.0", "-p:Candidate=true", "-p:NuGetAudit=false", "-p:UseSharedCompilation=false")
foreach ($os in @("win","linux")) {
    foreach ($mode in @("base","jit","hybrid")) {
        $project = if ($mode -eq "base") { "$old/benchmarks/Embedding.Cpu" } else { "benchmarks/Embedding.Cpu" }
        $flags = @()
        if ($mode -eq "hybrid") {
            $flags = @("-p:PublishReadyToRun=true", "-p:PrecompileHost=true")
        }
        $selfContained = if ($os -eq "win") { "false" } else { "true" }
        $dir = "$r/$os/$mode"
        dotnet publish $project @common -r "$os-x64" --self-contained $selfContained --artifacts-path "${dir}Obj" -o $dir @flags
    }
}
dotnet publish benchmarks/Embedding.Cpu @common -r win-x64 --self-contained true --artifacts-path "$r/win/aotObj" -o "$r/win/aot" -p:PublishAot=true -p:IlcInstructionSet=avx2 -p:UseWindowsThreadPool=false -p:OS=Windows_NT -p:OptimizationPreference=Speed
python -B benchmarks/CommunityCpu/round5/replay.py
python -B benchmarks/CommunityCpu/round5/replay.py --indices 1 --repeat 10 --output sustained
python -B benchmarks/Embedding.Cpu/round22/edges.py --base "$r/win/base" --new "$r/win/jit" --output "$r/edges" --extended --mask 3000
~~~

在独立 Linux 目录解开 `linux.tar`。复制 `platforms/linux.py`、`matrix.py`、`embedding.py`、`round5/replay.py` 到该目录。将 Windows 发布的三个 linux-x64 托管目录放到 `managed/{base,jit,hybrid}`，把本轮源码放到 `source`。使用 Linux .NET 11.0.101 SDK、11.0.1 编译包，在目标机编译 NativeAOT。Windows NativeAOT 以 AVX2 为目标，Linux 使用本机指令集。托管进程使用 `DOTNET_ReadyToRun=1`、`DOTNET_TieredCompilation=0`、`DOTNET_PROCESSOR_COUNT=4`。

~~~bash
sha256sum --quiet -c files.sha256
python3.12 -B linux.py --setup
chmod +x managed/{base,jit,hybrid}/Embedding.Cpu
dotnet publish source/benchmarks/Embedding.Cpu -c Release -f net11.0 -p:Candidate=true -p:NuGetAudit=false -p:PublishAot=true -p:IlcInstructionSet=native -p:OptimizationPreference=Speed -r linux-x64 --self-contained true -o aot
python3.12 -B replay.py
python3.12 -B replay.py --indices 1 --workers 4 --repeat 10 --output sustained
~~~

将 Linux 的 `results`、`sustained`、`aot/Embedding.Cpu` 按相对路径复制回 Windows 的 `$r/linux`，使用 `python -B benchmarks/CommunityCpu/round5/report.py` 重新检查全部向量与指纹并生成 CSV。
