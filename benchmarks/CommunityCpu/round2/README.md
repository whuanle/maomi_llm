# 第二轮 CPU 优化与社区复测

2026 年 12 月 27 日。以 `92cdc29` 为上一轮版本，复测 11 款模型。Windows 和 AMD Linux 各有 6 款单请求向量模型，全部在吞吐、P95、单条 CPU 时间、进程峰值内存四项领先同轮社区对照。按吞吐至少达到社区的 1.2 倍计算，两台机器各有 2 款 JIT 达标。Windows 四路查询吞吐领先 5 款，MiniLM 仍落后。

| 目标 | 本轮实测 | 进度 |
|---|---|---|
| 单条向量达到 1.2 倍 | Windows JIT 1.110–1.212 倍，AMD JIT 1.068–1.223 倍 | 各 2/6 |
| Windows 四路查询超过社区 | 多语 E5 达 446.89 条/s，MiniLM 低 3.8% | 吞吐 5/6，P95 2/6 |
| Marian ≥37 句/s 且 P95 <334 ms | Windows 38.60 句/s、340.13 ms，AMD 43.75 句/s、306.22 ms | AMD 达标 |
| 两款多语翻译 P95 降低 25% | 相对初始 BatchedAdapter，SMALL-100 降低 21.6%，M2M100 降低 16.1% | 继续优化 |
| YOLOv8n 持续 60 FPS | Windows 58.50，AMD 48.71 | Windows 1/6 轮达到 |
| Tiny 持续 150 页/s | Windows 完整 JIT 165.75，默认 143.01，AMD 完整 JIT 120.42 | Windows 完整 JIT 5/6 轮达到 |

[逐轮记录](rounds.csv) · [中位数、上下界、加载和首调](medians.csv) · [构建指纹](binaries.sha256) · [向量校验](vectors.csv) · [AMD 译文校验](translation.csv) · [检测框](yolo.csv) · [概率图](tiny.csv)

## 计量方式

Windows 11 x64、i5-13600KF 和 Ubuntu 26.04 x64、Ryzen 7 8745H 各绑定逻辑处理器 0、2、4、6。每个进程加载一个模型，使用固定数据、相同顺序和精度，.NET 11 Release。按轮次切换进程启动次序，在同机串行计时。每轮预热后回放 100 个输入，吞吐按整轮墙钟计算，P95 用最近秩，CPU 为用户和内核 CPU 毫秒总量除以完成数。峰值包括进程运行时、权重和输入。机器有后台负载，系统文件缓存可命中。Windows 短轮 CPU 读数受进程计时粒度限制。

每列独立取三轮中位数，Windows 视觉取六轮。成对数值依次为新版 Maomi / 同期社区。向量使用 MLQA 问题，计入分词、推理、池化及归一化。Windows 对照选 ONNX Runtime 1.32.0 和 OpenVINO 2026.5.1 中吞吐中位数更高者，其余指标也来自该引擎。AMD 向量对照为 ORT 1.32.0。YOLO 用 ORT .NET 1.23.2，翻译用 CTranslate2 4.9.3。

本目录计入 Windows 向量和 AMD 全部复测，共 231 个进程、23,100 次请求。另计 Windows [三款翻译](../../Translation.Cpu/round11/rounds.csv) 27 个、[YOLO 最终两批](../../VisionCpu/round4/metrics.csv) 18 个和 [Tiny](../../OcrCpu/tiny4/rounds.csv) 30 个。共 306 个计时进程、30,600 次回放，包含重复样本。单独的新旧向量配对、编译开关试跑及计时外校验另列。

## P0 单请求和四路并发

### Windows 单请求，JIT

| 模型 | 对照 | 条/s | 倍数 | P95 ms | CPU ms/条 | 峰值 MiB |
|---|---|---:|---:|---:|---:|---:|
| 中文 BGE | ORT | 413.25 / 345.86 | 1.195 | 3.33 / 3.72 | 9.38 / 11.72 | 155 / 201 |
| MiniLM L6 | ORT | 690.60 / 622.31 | 1.110 | 1.99 / 2.18 | 5.16 / 6.09 | 135 / 204 |
| 英文 BGE | ORT | 277.07 / 230.21 | 1.204 | 4.59 / 5.15 | 13.28 / 16.88 | 220 / 246 |
| 多语 E5 | OpenVINO | 306.99 / 261.44 | 1.174 | 4.33 / 5.18 | 12.97 / 13.59 | 317 / 1217 |
| E5 small v2 | OpenVINO | 336.68 / 277.83 | 1.212 | 3.84 / 4.59 | 11.41 / 13.59 | 219 / 337 |
| GTE small | ORT | 349.64 / 299.84 | 1.166 | 3.69 / 4.29 | 10.78 / 13.12 | 178 / 246 |

18 次逐轮比较全部领先当轮两个对照，单条 CPU 中位数节省 4.6%–21.3%。中文 BGE 以未舍入数据计算为 1.19484 倍。缩小短输入工作区、复用调度回调和优化面板、注意力及 GELU 后，独立新旧 JIT 配对中 16/18 次单请求更快。四路段落的 MiniLM 吞吐下降 6.0%。[实现和新旧配对](../../Embedding.Cpu/round22/README.md)

### Windows 四路独立查询，共享一个模型

| 模型 | 条/s | P95 ms | CPU ms/条 | 峰值 MiB |
|---|---:|---:|---:|---:|
| 中文 BGE | 554.19 / 474.72 | 9.16 / 10.60 | 6.88 / 8.12 | 196 / 200 |
| MiniLM L6 | 966.29 / 1004.04 | 6.45 / 5.22 | 3.75 / 3.75 | 152 / 203 |
| 英文 BGE | 411.01 / 388.16 | 12.53 / 12.65 | 9.38 / 9.53 | 249 / 245 |
| 多语 E5 | 446.89 / 436.15 | 12.05 / 11.69 | 8.75 / 9.06 | 317 / 1131 |
| E5 small v2 | 489.15 / 466.41 | 10.95 / 10.58 | 8.12 / 8.12 | 226 / 244 |
| GTE small | 512.06 / 485.76 | 12.57 / 10.75 | 7.50 / 7.81 | 193 / 244 |

六款对照均为 ORT。MiniLM 有一轮跑赢，三轮中位数落后 37.75 条/s，P95 高 1.23 ms。GTE 高 1.82 ms。多语 E5 比上次社区复测的 327.76 条/s 提高，但两次的系统负载有差异。同一时段直接比较两版，多语 E5 从 371.64 提到 407.68 条/s，增幅 9.7%。

### Windows 八路英译中

| 模型 | 旧版句/s | 新版 / CT2 句/s | P95 ms | CPU ms/句 | 峰值 MiB |
|---|---:|---:|---:|---:|---:|
| Marian | 35.23 | 38.60 / 28.71 | 340 / 361 | 100 / 137 | 503 / 550 |
| SMALL-100 | 11.40 | 12.83 / 8.24 | 1067 / 1253 | 297 / 467 | 1973 / 2179 |
| M2M100-418M | 5.65 | 5.84 / 4.21 | 2230 / 2222 | 648 / 915 | 2914 / 3380 |

新旧版均显式选择 FilteredAdapter，八路请求共享四个计算许可，包含排队和分词。词表索引构建和筛选优化使三款模型加载耗时分别从 692、3416、2865 降至 146、1264、720 ms。Marian 和 M2M100 相对旧版的工作集各增加约 29 MiB。M2M100 的 P95 高于 CT2 7.29 ms。900 次译文和生成 ID 均与旧版、CT2 一致。[翻译实现、精度与复测](../../Translation.Cpu/round11/README.md)

## P1 Windows 图像与检测网络

| 路径 | 旧版 | 新版 / 社区 | P95 ms | CPU ms/张或页 | 峰值 MiB |
|---|---:|---:|---:|---:|---:|
| YOLOv8n，JPEG 到框，FPS | 49.83 | 58.50 / 37.06 | 20.58 / 32.05 | 58.36 / 105.63 | 149 / 189 |
| Tiny，默认，页/s | 127.67 | 143.01 / 122.60 | 40.30 / 35.67 | 27.58 / 31.88 | 831 / 733 |
| Tiny，完整 JIT，页/s | 160.21 | 165.75 / 122.60 | 28.23 / 35.67 | 23.20 / 31.88 | 824 / 733 |

YOLO 调整卷积分块与四核任务划分，六轮均超出旧版和 ORT。3,054 个框及另外 30 份完整预测与旧版一致。[YOLO 复测](../../VisionCpu/round4/README.md)

Tiny 输入为张量，输出为概率图，社区对照用 OpenVINO 静态形状。将前段卷积、拼接与下采样合并，逐位核对相邻窗口后复用结果。两种编译模式分别验证 40,960,000 个浮点值。完整 JIT 峰值下降 35 MiB，仍比 OpenVINO 多约 92 MiB。[Tiny 复测与编译设置](../../OcrCpu/tiny4/README.md)

## P2 AMD Linux 和 Windows NativeAOT

### Ryzen 7 8745H，Ubuntu 26.04 x64

| 模型 | 旧版 | 新版 / 社区，每秒 | P95 ms | CPU ms/条 | 峰值 RSS MiB |
|---|---:|---:|---:|---:|---:|
| 中文 BGE | 322.50 | 370.53 / 328.63 | 3.39 / 3.78 | 10.06 / 12.19 | 178 / 209 |
| MiniLM L6 | 517.48 | 645.72 / 570.33 | 2.07 / 2.12 | 5.71 / 7.00 | 166 / 211 |
| 英文 BGE | 222.18 | 256.06 / 233.52 | 4.66 / 4.97 | 14.50 / 17.14 | 250 / 253 |
| 多语 E5 | 202.55 | 267.52 / 250.44 | 4.58 / 4.80 | 14.03 / 15.95 | 368 / 1169 |
| E5 small v2 | 246.94 | 317.41 / 263.98 | 3.94 / 4.39 | 12.21 / 15.13 | 243 / 253 |
| GTE small | 281.12 | 332.98 / 272.33 | 3.87 / 4.24 | 11.35 / 14.68 | 198 / 254 |
| Marian | 38.38 | 43.75 / 22.66 | 306 / 443 | 87.33 / 176.38 | 523 / 394 |
| YOLOv8n | 48.90 | 48.71 / 30.43 | 24.87 / 34.51 | 62.75 / 131.40 | 170 / 225 |
| Tiny 默认 | 95.57 | 112.33 / 70.95 | 49.75 / 60.23 | 35.36 / 55.50 | 837 / 755 |
| Tiny 完整 JIT | 107.93 | 120.42 / 70.95 | 38.12 / 60.23 | 32.59 / 55.50 | 832 / 755 |

- 单请求向量 17/18 轮吞吐高于 ORT。按模型中位数计算，CPU 节省 12.1%–22.6%。E5 small v2 和 GTE 达到 1.2 倍。英文 BGE、MiniLM 和多语 E5 比旧版消耗更多单条 CPU，六款峰值也比旧版多 0.25–2.20 MiB。
- Marian 的进程峰值比 CT2 多约 130 MiB。YOLO 的吞吐比旧版低 0.4%，P95 高 0.04 ms。Tiny 两种模式共享同一组 ORT 结果。
- 1,800 条新版向量逐位等于旧版，与 ORT 最大分量差为 3.13×10⁻⁷。Windows 各组 Maomi 向量也与组内参考逐位一致，社区最大差为 3.43×10⁻⁷。300 次 Marian 译文和生成 ID 完全一致。1,527 个 YOLO 框与旧版一致，两侧与 ORT 均无漏配。Tiny 新旧 100 页概率图逐字节一致，ORT 与旧版在 0.2 阈值处有 4 个像素分类不同。

### Windows 单请求 NativeAOT

| 模型 | 旧 AOT → 新 AOT 条/s | 新 JIT / 新 AOT 加载加首调 ms | 新 JIT / 新 AOT 峰值 MiB |
|---|---:|---:|---:|
| 中文 BGE | 358.20 → 392.45 | 232 / 23 | 155 / 126 |
| MiniLM L6 | 640.21 → 675.83 | 235 / 27 | 135 / 107 |
| 英文 BGE | 245.65 → 277.17 | 254 / 39 | 220 / 191 |
| 多语 E5 | 235.98 → 301.39 | 398 / 147 | 317 / 288 |
| E5 small v2 | 293.37 → 356.77 | 252 / 40 | 219 / 191 |
| GTE small | 305.37 → 368.75 | 257 / 45 | 178 / 150 |

新旧 AOT 均使用 AVX2 和托管线程池。新 AOT 的六款热态吞吐均高于相应社区对照，英文 BGE、E5 small v2、GTE 达到 1.2 倍。MiniLM 和多语 E5 比新 JIT 分别低 2.1% 和 1.8%。加载加首调按每轮两个时间之和取中位数，进程启动和运行时导入的计时边界随入口而异。

## 复跑

从仓库根目录使用 PowerShell 7。按[第一轮平台说明](../platforms/README.md)生成冻结输入、命令、`p2/new-managed` 及 Linux 打包文件。本轮旧向量和视觉使用第一轮的新版，翻译对比第 10 轮与第 11 轮。每次换构建使用新的 r2 目录，避免沿用已有 done 标记。向量 Windows 脚本重放原始命令并改写输出位置。

~~~powershell
$env:CPU_LAB = "G:/community-cpu-1227"
$r = "$env:CPU_LAB/r2"
$bench = "benchmarks/CommunityCpu/round2"
$release = @("-c", "Release", "-f", "net11.0", "-p:NuGetAudit=false")
dotnet build benchmarks/Embedding.Cpu @release -p:Candidate=true -p:IsPackable=false -o "$r/embed"
dotnet publish benchmarks/Embedding.Cpu @release -r win-x64 -p:PublishAot=true -p:Candidate=true -p:IlcInstructionSet=avx2 -p:UseWindowsThreadPool=false -p:OS=Windows_NT -o "$r/aot"
python -B "$bench/windows.py"
python -B "$bench/windows.py" --four
$linux = @("-r", "linux-x64", "--self-contained", "true")
dotnet publish benchmarks/Embedding.Cpu @release @linux -p:Candidate=true -o "$r/pub-embed"
dotnet publish benchmarks/VisionCpu @release @linux -p:IsPackable=false -o "$r/pub-vision"
~~~

Linux 端取第一轮的 linux.tar、det.tar 和当前 platforms 下两个 Linux 脚本，解包、校验并执行一次 `python3.12 -B linux.py --setup`。将第一轮 candidate 的四个应用完整复制到 base 对应目录作为旧版。向 candidate/embed、candidate/vision 分别覆盖本轮 pub-embed 和 pub-vision 的发布文件。在 candidate/ocr 中用本轮 [Tiny 构建](../../OcrCpu/tiny4/README.md)的 Runtime.Onnx 和 Tiny.Det.Fp32 两个 DLL 覆盖同名文件，在 candidate/mt 中用[第 11 轮构建](../../Translation.Cpu/round11/README.md)的 Runner.dll 和 Marian 模型 DLL 覆盖同名文件。确认四个 Linux 可执行文件仍有执行权限。两个翻译版本都用 FilteredAdapter。

~~~bash
mapfile -t models < <(python3.12 -B -c 'from linux import models; print(*models[:6], sep="\n")')
python3.12 -B linux.py --filtered-base --candidate candidate --out emb --tasks "${models[@]}"
python3.12 -B linux.py --filtered-base --candidate candidate --out translation --tasks marian
python3.12 -B linux.py --filtered-base --candidate candidate --out yolofinal --tasks yolo
python3.12 -B linux_det.py
~~~

把 emb、translation、yolofinal 和 detected 四个结果目录复制到 Windows 的 `$r`，执行 `python -B "$bench/aggregate.py"`。该命令校验逐条输出并写出本目录六份 CSV。Windows 的翻译、YOLO、Tiny 复测命令与计时记录见各专项报告。
