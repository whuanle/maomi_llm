# 第三轮 CPU 推理优化和社区对照

2026 年 12 月 27 日。上一轮代码为 `1671465`。本轮优化 6 款向量模型、3 款翻译模型、YOLOv8n 和 Tiny 检测网络。Windows 11 的 i5-13600KF 与 Ubuntu 26.04 的 Ryzen 7 8745H 均只使用逻辑处理器 0、2、4、6 所在的四个物理核心。

| 工作量 | 吞吐领先社区的模型数 | P95 更低 | 每条 CPU 时间更少 | 峰值更低 | 每轮都领先吞吐的模型数 |
|---|---:|---:|---:|---:|---:|
| Windows 单条向量 | 6/6 | 6/6 | 6/6 | 6/6 | 5/6 |
| Windows 四路向量 | 6/6 | 5/6 | 6/6 | 5/6 | 4/6 |
| Linux 单条向量 | 6/6 | 6/6 | 6/6 | 6/6 | 5/6 |
| Linux 四路向量 | 2/6 | 1/6 | 4/6 | 3/6 | 1/6 |

前四项按各自指标的轮次中位数比较。Windows 取 ONNX Runtime 1.32.0 与 OpenVINO 2026.5.1 中吞吐中位数较高者，本次各组均为 ORT。最后一列逐轮取该轮最快社区引擎。Linux 向量使用 ORT 1.32.0。每进程仅加载一个模型，.NET 11 Release JIT。单条和四路是独立测试，四路共享权重、并行处理四条请求。

[中位数与吞吐范围](medians.csv) · [逐轮耗时和资源](rounds.csv) · [向量误差](vectors.csv) · [Windows Tiny](tiny-windows.csv) · [AMD 概率图](tiny.csv) · [AMD 检测框](yolo.csv) · [AMD 译文](translation.csv) · [二进制指纹](binaries.sha256)

## P0 四路向量

下表的三项吞吐依次为旧版、新版、社区对照。其余数对为新版 / 社区。吞吐按预热后的成功数除以整轮墙钟秒数。延迟为单次调用时长，P95 使用最近秩。CPU 是进程用户态及内核态时间总和除以完成数。峰值含模型、运行时、输入与工作区。

### Windows

| 模型 | 条/s，旧 → 新 / ORT | P95 ms | CPU ms/条 | 峰值 MiB |
|---|---:|---:|---:|---:|
| 中文 BGE | 535.80 → 569.00 / 467.63 | 9.57 / 11.22 | 6.80 / 7.81 | 196 / 200 |
| MiniLM L6 | 990.93 → 1197.19 / 996.52 | 4.87 / 5.23 | 3.05 / 3.67 | 150 / 203 |
| 英文 BGE | 407.95 → 451.09 / 383.32 | 11.42 / 13.03 | 8.59 / 10.16 | 249 / 244 |
| 多语 E5 | 407.23 → 469.28 / 425.36 | 11.24 / 12.80 | 8.05 / 9.22 | 317 / 1131 |
| E5 small v2 | 414.49 → 528.95 / 429.65 | 11.16 / 12.97 | 7.11 / 8.05 | 234 / 244 |
| GTE small | 451.21 → 505.87 / 470.02 | 11.46 / 11.36 | 7.34 / 8.05 | 193 / 244 |

MiniLM 旧版六轮中位数比 ORT 低 0.6%，新版高 20.1%，六轮逐轮都更快。P95 从 6.57 降到 4.87 ms。GTE 的 P95 从 13.11 降到 11.46 ms，比 ORT 高 0.10 ms。英文 BGE 多用 4.26 MiB。四路逐轮对照共 33/36 次吞吐领先。

### AMD Linux

| 模型 | 条/s，旧 → 新 / ORT | P95 ms | CPU ms/条 | 峰值 MiB |
|---|---:|---:|---:|---:|
| 中文 BGE | 475.74 → 526.43 / 470.24 | 10.76 / 11.28 | 7.12 / 8.20 | 215 / 207 |
| MiniLM L6 | 835.80 → 1000.72 / 1132.31 | 6.91 / 4.47 | 3.46 / 3.30 | 171 / 210 |
| 英文 BGE | 360.31 → 410.91 / 417.48 | 13.38 / 11.87 | 9.02 / 9.22 | 271 / 254 |
| 多语 E5 | 411.25 → 429.92 / 467.96 | 13.37 / 11.46 | 8.51 / 8.16 | 356 / 1167 |
| E5 small v2 | 446.69 → 513.50 / 514.99 | 12.67 / 10.01 | 7.28 / 7.45 | 257 / 252 |
| GTE small | 454.52 → 564.18 / 546.57 | 10.09 / 9.63 | 6.76 / 7.00 | 212 / 252 |

这是新增的 Linux 并发测试。六款相对旧版吞吐都提高，P95 和单条 CPU 都下降。与 ORT 比较，MiniLM 低 11.6%，多语 E5 低 8.1%，英文 BGE 低 1.6%，E5 small v2 低 0.3%。后两款各有三轮领先。GTE 吞吐提高到 ORT 的 1.03 倍，P95 高 0.46 ms。

## P0 单条向量

| 模型 | Windows 条/s，旧 → 新 / ORT | 新版倍数 | Linux 条/s，旧 → 新 / ORT | 新版倍数 |
|---|---:|---:|---:|---:|
| 中文 BGE | 376.05 → 390.94 / 311.68 | 1.254 | 370.39 → 395.22 / 332.10 | 1.190 |
| MiniLM L6 | 625.96 → 654.01 / 493.93 | 1.324 | 633.27 → 718.15 / 603.45 | 1.190 |
| 英文 BGE | 193.42 → 271.65 / 208.85 | 1.301 | 252.21 → 296.14 / 233.06 | 1.271 |
| 多语 E5 | 296.92 → 298.66 / 220.62 | 1.354 | 269.28 → 290.13 / 247.85 | 1.171 |
| E5 small v2 | 343.00 → 380.75 / 269.26 | 1.414 | 318.50 → 352.13 / 264.44 | 1.332 |
| GTE small | 352.41 → 391.79 / 290.09 | 1.351 | 330.53 → 364.28 / 272.86 | 1.335 |

Windows 六款的吞吐中位数均达到同期最快对照的 1.2 倍，逐轮为 32/36 次，英文 BGE 某一轮只有 0.83 倍。工作站存在后台负载，Windows MiniLM 的 ORT 中位数为 493.93 条/s，[上一轮](../round2/README.md)为 622.31。AMD 上英文 BGE、E5 small v2 和 GTE 达到 1.2 倍。Windows 多语 E5 的 P95 比旧版高 0.22 ms，MiniLM 的 CPU 时间比旧版高 0.39 ms/条。

实现通过首遍矩阵计算预取权重，并在超过半数 CPU 许可已占用时减少短任务争用。本轮主表中所有新版向量均与旧版逐位一致，社区最大分量绝对差为 3.43×10⁻⁷。独立专项测试中，GTE 四路长段落吞吐下降 7.4%，MiniLM 段落 P95 升高 8.20 ms，多语 E5 单请求下降 2.1%。专项和主表使用不同时间段，保留两组结果。[向量专项、长段落和边界输入](../../Embedding.Cpu/round23/README.md)

## P0 八路英译中

八路闭环客户端共享四个计算许可，计时含排队、分词、推理和反分词。Maomi 使用 FilteredAdapter，CT2 4.9.3 使用单实例四线程八句批次。FP32、贪心、上限 160 词元。实现增加有界让出，给相邻解码请求合成三行的机会，三行估分时复用同一组词表权重。

| 模型与环境 | 句/s，旧 → 新 / CT2 | P95 ms，旧 → 新 / CT2 | CPU ms/句，新 / CT2 | 峰值 MiB，新 / CT2 |
|---|---:|---:|---:|---:|
| Marian Windows | 37.86 → 37.54 / 26.23 | 349.87 → 346.34 / 410.43 | 99.69 / 145.62 | 475 / 550 |
| SMALL-100 Windows | 12.18 → 13.07 / 8.33 | 1082.08 → 1026.95 / 1300.57 | 290.16 / 469.84 | 1970 / 2179 |
| M2M100-418M Windows | 5.89 → 5.84 / 3.93 | 2328.48 → 2232.02 / 2563.97 | 646.88 / 952.81 | 2891 / 3380 |
| Marian Linux | 41.63 → 43.80 / 23.43 | 326.00 → 301.86 / 427.50 | 87.03 / 170.51 | 512 / 393 |

- Windows 合并[专项首批](../../Translation.Cpu/round12/rounds.csv)和[集成复测](translation-windows.csv)。首批后补上显式 Scalar 的回退判断。两批计时均使用 AVX2，M2M100 的两批结果方向不同，又在其余任务结束后独立跑三轮。Marian、SMALL-100 各六轮，M2M100 共九轮。每列独立取所有轮次的中位数。
- Windows Marian 仅两轮同时达到 37 句/s、P95 低于 334 ms。集成三轮中位数为 40.21 句/s、321.81 ms。AMD 三轮均满足两项，但进程峰值比 CT2 多 119 MiB。
- SMALL-100 的 P95 五轮低于同期旧版。相比初始 1360 ms 下降 24.5%，距离降低 25% 的目标还差 6.95 ms。M2M100 七轮的 P95 低于旧版，相比初始 2657 ms 下降 16.0%。新版 Marian 和 M2M100 在 Windows 的吞吐中位数较旧版各低约 0.9%，新增等待使累计托管分配上升。[实现与分配明细](../../Translation.Cpu/round12/README.md)
- 2,100 次 Windows 和 300 次 AMD 新版译文、生成 ID 及长度与旧版、CT2 一致。另用显式 Scalar 模式运行 SMALL-100 和 M2M100 的公开调用示例，译文、Token ID、事件流、限长及释放检查均通过。

## P1 OCR 和 YOLO

| 平台与路径 | 吞吐，旧 → 新 / 社区 | P95 ms | CPU ms/张或页 | 峰值 MiB |
|---|---:|---:|---:|---:|
| Windows Tiny 默认 | 124.77 → 127.63 / 121.07 | 46.88 / 36.34 | 30.55 / 32.19 | 609 / 733 |
| Windows Tiny 完整 JIT | 155.73 → 169.31 / 121.07 | 28.04 / 36.34 | 22.66 / 32.19 | 611 / 733 |
| Linux Tiny 默认 | 105.38 → 108.54 / 70.80 | 53.47 / 58.65 | 36.73 / 56.10 | 625 / 755 |
| Linux Tiny 完整 JIT | 120.45 → 123.96 / 70.80 | 36.87 / 58.65 | 31.56 / 56.10 | 622 / 755 |
| Windows YOLOv8n | 58.82 → 59.15 / 36.89 | 19.30 / 31.41 | 57.34 / 106.09 | 149 / 190 |
| Linux YOLOv8n | 52.08 → 53.38 / 29.96 | 21.57 / 35.30 | 60.61 / 133.47 | 168 / 224 |

### Tiny 的两种内存开销

四会话共用一份权重，四个计算许可。对照为 Windows OpenVINO 静态网络和 Linux ORT，每路单线程。每轮预载相同的 640×640 FP32 输入，计时从输入张量到概率图。默认模式显式开启分层编译和 ReadyToRun，完整 JIT 同时关闭两项。Windows 完整 JIT 六轮为 131.23、168.45、170.17、129.81、171.40、170.40 页/s，四轮过 150。默认配置六轮均低于 150。Linux 默认 P95 比旧版高 2.45 ms。

| Windows 完整 JIT | 加载器 | 运行库 | 进程峰值 MiB | 四会话受控预留 B |
|---|---|---|---:|---:|
| legacy | 原加载器 | 旧版 | 824.26 | 129,709,422 |
| base | 直接读入 FP32 | 旧版 | 642.41 | 129,709,422 |
| new | 直接读入 FP32 | 新版 | 610.81 | 77,280,622 |

- 基准程序先前为每个输入临时分配字节副本。改成直接读取到最终张量，并对同一批字节做 SHA-256 校验。单独更改加载器，峰值中位数减少 181.85 MiB。表中的新旧推理库使用同一份 Runner.dll。
- 生产运行库把检测前段的私有中间结果挪到输入与环形缓冲都可避开的位置。运行前检查消费关系和生命周期，确认两个残差操作可原地覆盖，再让后续深度卷积使用该位置。单会话工作区从 28.125 降到 15.625 MiB，四会话共减少 50 MiB。相同加载器下的 Windows 进程峰值下降 31.60 MiB。进程峰值还受实际触及的页面和运行时影响。
- 修复 Small 的 640×640 路径共享 Tiny 内核时对 24 个输出通道和 48 个输入通道的形状误判。真实 Small、Tiny 整页测试通过。Tiny 回归覆盖六种图案、多许可、并发、取消、预算不足及标量回退。Windows 两种编译模式和 AMD 完整 JIT 各核对 40,960,000 个概率值，新旧逐位一致。AMD ORT 在 0.2 阈值上有 4 个像素判定不同。

### YOLOv8n

计时覆盖 COCO JPEG 的 Skia 解码、补边、推理和输出框，社区对照为 ORT .NET 1.23.2。AVX-512 路径调整 Winograd 计算块。C2f 分支和残差只在输入窗口逐位相同时复用结果。Windows 六轮仅一轮达到 60 FPS，吞吐提高约 0.55%，小于轮间波动。AMD 三轮有两轮超过旧版。两平台合计 4,581 个框与旧版一致。[视觉专项和 Windows 明细](../../VisionCpu/round5/README.md)

## 统计范围与复测

各引擎轮换启动，每进程预热后计时 100 条，CPU 核心由同一互斥锁串行使用。两台机器各自执行。主表 492 轮，加 Windows Tiny 36 轮、YOLO 18 轮和翻译 63 轮，共 609 个进程、60,900 次计时回放，含重复输入。计时外校验、初筛、向量专项旧版配对单列。Windows 有其他后台工作，未锁频。接近的排名和少数慢轮需结合逐轮结果解读。

- Windows 向量每项先轮换三次，再反转同轮顺序重测三次。Linux 四路两批各三轮。Linux 单条各三轮，多语 E5 首轮波动大，补一批三轮并合并统计。每列独立取中位数。向量请求均执行分词、FP32 网络、池化和归一化，单路使用四线程 ORT，四路共享一个单线程 ORT 会话，由四个调用线程并发推理。向量的四路 P95 按单条执行起止时间计算。
- Windows 两种 Tiny 编译配置、YOLO 各六轮，Linux Tiny、YOLO 和 Marian 各三轮。Linux 侧早期 Tiny 测试的旧参考脚本未记录 RSS 峰值，更新为仓库版本后整组重新计时并再次核对全部概率图。
- 先按[第二轮步骤](../round2/README.md)保留冻结输入、模型、引擎及构建。Windows 示例在仓库根目录运行。每次更换二进制使用全新的 r3 目录。向量使用 PackedAdapter 或相应的模型专用入口，翻译使用 FilteredAdapter。新译文、生成 ID 及长度均对照上轮旧版、历史输出和 CT2 校验。

~~~powershell
$env:CPU_LAB = "G:/community-cpu-1227"
$r = "$env:CPU_LAB/r3"
$flags = @("-c", "Release", "-f", "net11.0", "-p:NuGetAudit=false", "-p:IsPackable=false")
dotnet build benchmarks/Embedding.Cpu @flags -p:Candidate=true -o "$r/emb23/trial3"
$win = "benchmarks/CommunityCpu/round2/windows.py"
$jit = "$r/emb23/trial3/Embedding.Cpu.dll"
python -B $win --compare-jit $jit --four
python -B $win --compare-jit $jit
python -B $win --compare-jit $jit --reverse
python -B $win --compare-jit $jit --four --reverse
dotnet build benchmarks/OcrCpu/Runner @flags -o "$r/tiny"
Copy-Item "$r/tiny" "$r/tiny-base" -Recurse
foreach ($name in "Maomi.LLM.Runtime.Onnx.dll","Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32.dll") {
    Copy-Item "$env:CPU_LAB/r2/skip/$name" "$r/tiny-base/$name" -Force
}
foreach ($batch in "tiny-a","tiny-b") {
    python -B benchmarks/OcrCpu/tiny4/measure.py "$r/tiny/Runner.dll" "$r/$batch" --base "$r/tiny-base/Runner.dll" --legacy "$env:CPU_LAB/r2/skip/Runner.dll"
}
$compare = "benchmarks/Translation.Cpu/round11/compare.py"
python -B $compare "$r/mtfinal" --old G:/mt11/v2 --extended
New-Item -ItemType Directory "$r/mt-check"
Copy-Item "$r/mtfinal/bin" "$r/mt-check/bin" -Recurse
python -B $compare "$r/mt-check" --old G:/mt11/v2 --extended --mode run --families m2m100
dotnet publish benchmarks/Embedding.Cpu -c Release -f net11.0 -r linux-x64 --self-contained true -p:Candidate=true -o "$r/pub"
~~~

Linux 端使用第二轮 candidate 作为 base 并复制一份为 candidate。按 [平台说明](../platforms/README.md)准备环境和四个应用，把本轮 platforms 下的 linux.py、linux_det.py 和 OcrCpu/reference/run.py 分别放在根目录及 det/ort.py。两套 ocr 均使用本轮 Runner.dll，candidate/ocr 另覆盖本轮 Runtime.Onnx 与 Tiny.Det.Fp32 两个 DLL。在 candidate/embed 覆盖本轮 linux-x64 发布的 Maomi.*.dll 和 Embedding.Cpu.dll，在 candidate/vision 覆盖第 5 轮 Yolo.dll，在 candidate/mt 覆盖第 12 轮 Runner.dll 与 Marian.dll。

~~~bash
mapfile -t models < <(python3.12 -B -c 'from linux import models; print(*models[:6], sep="\n")')
python3.12 -B linux.py --candidate candidate --out emb3 --tasks "${models[@]}"
python3.12 -B linux.py --candidate candidate --out e5repeat --tasks multilingual-e5-small
python3.12 -B linux.py --candidate candidate --out amdfour --queries 4 --tasks "${models[@]}"
python3.12 -B linux.py --candidate candidate --out amdfour2 --queries 4 --tasks "${models[@]}"
python3.12 -B linux.py --candidate candidate --out yoloreuse --tasks yolo
python3.12 -B linux.py --filtered-base --candidate candidate --out mt3 --tasks marian
python3.12 -B linux_det.py
~~~

把 Linux 上的 detected 目录复制到 Windows 的 `$r/measured/detected`，其余六个结果目录复制到 `$r` 下。运行 `python -B benchmarks/CommunityCpu/round3/aggregate.py --old G:/mt11/v2` 校验输入、输出和轮次，并重建 CSV。
