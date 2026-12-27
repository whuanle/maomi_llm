# 第七轮 CPU 复测 · Tiny 检测、翻译与 YOLOv8n

2026 年 12 月 27 日，Windows 11 的 i5-13600KF 与 Ubuntu 的 Ryzen 7 8745H 各绑定逻辑处理器 0、2、4、6，.NET 11 Release。共启动 177 个计时进程，完成 17,700 次样本回放，包含重复输入。主对照 153 个进程，另有 24 个进程检查解码分块大小。[逐轮数据](rounds.csv) · [各项中位数](medians.csv)

## P0 · Tiny FP32 检测

同一批 640×640 输入张量，四会话、四个计算许可，计时从网络输入到概率图。Windows 社区对照为静态图 OpenVINO 2026.5.1，Linux 为 ONNX Runtime 1.32.0。默认模式打开分层编译和 ReadyToRun，完整 JIT 关闭这两项。每个平台共用同一批社区对照。

每格依次列出旧版、候选和社区。每次进程预热后计时 100 页，P95 取第 95 个有序值，各列在所有轮次上独立取中位数。CPU 时间含所有线程，峰值含预载的输入和运行时。

| 环境 | 页/s | P95 ms | CPU ms/页 | 峰值 MiB |
|---|---:|---:|---:|---:|
| Windows 默认 | 141.01 / 150.42 / 121.90 | 43.94 / 40.60 / 35.65 | 27.34 / 25.55 / 31.80 | 612 / 608 / 732 |
| Windows 完整 JIT | 168.29 / 172.89 / 121.90 | 27.66 / 27.90 / 35.65 | 22.50 / 21.56 / 31.80 | 610 / 611 / 732 |
| Linux 默认 | 104.98 / 115.03 / 71.47 | 54.37 / 47.68 / 59.12 | 37.88 / 34.69 / 55.20 | 624 / 624 / 754 |
| Linux 完整 JIT | 122.71 / 124.64 / 71.47 | 37.63 / 37.20 / 59.12 | 32.21 / 31.69 / 55.20 | 621 / 622 / 754 |

- 默认模式的九次配对中，吞吐与 P95 每轮都优于旧版。Windows 默认有 4/6 轮达到 150 页/s，P95 比 OpenVINO 高 4.95 ms。完整 JIT 有 6/6 轮达到目标，P95 比旧版高 0.24 ms。Linux 两种模式都未达到 150 页/s。
- 在 [八处 3×3 深度卷积](../../../src/Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32/Depthwise3.cs) 上用三行循环缓冲，每次处理 40 个像素。滑窗、Sigmoid、广播和按平面运算在首次 JIT 时直接生成优化代码。四会话受控预留 77,280,622 B。
- Windows 两批均校验两种运行模式，Linux 校验完整 JIT。每组 100 页、40,960,000 个 FP32 值与冻结输出或同期旧版逐位一致。Linux ORT 与旧版在 0.2 阈值上相差 4 个像素。这一项只覆盖检测网络，整页识别与标注 F1 沿用前轮范围。[Windows 校验](tiny-windows.csv) · [Linux 校验](tiny-linux.csv)

## P1 · FP32 英译中

FLORES-200 dev 英译中，10 句预热，100 句计时。八路闭环客户端共享四个计算许可，耗时包含排队、分词、编码、解码和反分词。Maomi 两版均选 FilteredAdapter，Marian 使用 pool，多语模型使用 default。CTranslate2 4.9.3 使用单实例四线程、每批八句。均用贪心解码，最多生成 160 个词元。

[词表筛选](../../../src/ModelKernels/VocabularyFilter.cs)构建索引时直接写入 32 列交错布局，并在转换时计算行和。最终候选词仍按原始 FP32 权重精算。主表的候选把解码批处理的临时 K/V 镜像从 16 词元缩到 8 词元。会话本身的缓存块仍是 16 词元。

| 模型与环境 | 句/s | P95 ms | CPU ms/句 | 峰值 MiB | 加载 ms |
|---|---:|---:|---:|---:|---:|
| Windows Marian | 41.20 / 40.37 / 29.05 | 323.28 / 336.98 / 379.25 | 92.66 / 94.53 / 133.91 | 506 / 508 / 550 | 147.3 / 142.0 / 287.2 |
| Windows SMALL-100 | 13.68 / 13.30 / 8.57 | 994.96 / 1020.26 / 1158.89 | 283.91 / 290.78 / 461.72 | 1971 / 1968 / 2179 | 1257.6 / 1235.8 / 999.5 |
| Windows M2M100-418M | 6.17 / 5.91 / 4.52 | 2182.20 / 2257.07 / 2123.92 | 616.25 / 650.86 / 864.38 | 2879 / 2868 / 3380 | 720.0 / 672.8 / 1528.5 |
| Linux Marian | 41.32 / 43.08 / 22.53 | 323.00 / 308.72 / 429.97 | 92.72 / 89.38 / 177.35 | 531 / 518 / 393 | 141.4 / 128.7 / 179.1 |
| Linux SMALL-100 | 10.63 / 10.69 / 5.22 | 1222.96 / 1257.29 / 1896.04 | 290.48 / 287.09 / 766.12 | 2028 / 2021 / 1411 | 1169.4 / 1100.8 / 541.9 |
| Linux M2M100-418M | 5.63 / 5.67 / 3.33 | 2375.86 / 2437.45 / 2673.14 | 572.20 / 564.69 / 1198.86 | 2874 / 2890 / 2038 | 681.2 / 628.7 / 752.9 |

- 每组各跑三轮，Windows M2M100 另反转轮内顺序补测三轮，表内合并全部六轮。相较 CT2，六组吞吐和单句 CPU 时间都领先，五组 P95 更低。Windows M2M100 的 P95 高 133.15 ms。Linux 的三个模型分别多用约 125、610、852 MiB 峰值内存。
- 相比旧版，六组加载更快。Windows 三组吞吐均回退，CPU 时间增加。Marian 达到 37 句/s，P95 仍高于 334 ms。SMALL-100 距离 1020 ms 目标还差 0.26 ms。M2M100 距离 1992.75 ms 目标还差约 264 ms。Linux Marian 的吞吐与 P95 同时改善，两款多语模型 P95 各有回退。
- [校验明细](translation.csv)覆盖 87 个翻译进程的 8,700 次回放，包含下方分块实验。逐条对照冻结译文、生成 ID、源词元数、输入词元数、生成长度、限长标记，全部相同。Maomi 许可峰值不超过四，卸载后剩余预留为零。CSV 的 first_ms 对 Maomi 记录单句，对 CT2 记录首个八句批次的最大延迟，两者的工作量不同。

### 多语模型的临时 K/V 镜像

额外交错跑三轮，两版使用相同的新词表打包算法。各格为 8 / 16 词元。累计分配按计时区间的 100 句合计，峰值按进程工作集统计。

| 平台和模型 | 句/s | P95 ms | 峰值 MiB | 累计托管分配 MiB |
|---|---:|---:|---:|---:|
| Windows SMALL-100 | 12.88 / 13.02 | 1044.01 / 1036.98 | 1967.94 / 1971.14 | 272.61 / 269.27 |
| Windows M2M100-418M | 5.77 / 5.77 | 2257.16 / 2262.20 | 2893.77 / 2895.48 | 1068.33 / 1080.97 |
| Linux SMALL-100 | 10.73 / 10.70 | 1275.26 / 1234.37 | 2020.51 / 2030.84 | 254.07 / 262.00 |
| Linux M2M100-418M | 5.65 / 5.61 | 2413.27 / 2389.41 | 2888.98 / 2892.55 | 1009.75 / 1050.77 |

保留 8 词元方案。四组峰值中位数都更低，三组累计分配更少。代价是三个分组的 P95 更高，其中 Linux 两组分别高 40.89 和 23.86 ms。两种分块的吞吐差距均在约 1.1% 以内，接近轮间波动。

## P2 · YOLOv8n

COCO JPEG 经 Skia 解码、缩放补边到 640×640、推理并输出检测框。置信度 0.25，IoU 阈值 0.45，单路四线程。社区对照为 ORT .NET 1.23.2。Windows 在两批六轮之后，因首批波动追加三轮，Linux 正序及逆序各三轮。

| 环境 | FPS | P95 ms | CPU ms/张 | 峰值 MiB |
|---|---:|---:|---:|---:|
| Windows | 59.44 / 60.78 / 37.64 | 18.39 / 17.96 / 31.10 | 57.50 / 55.62 / 104.38 | 149 / 149 / 188 |
| Linux | 50.20 / 52.67 / 30.27 | 23.95 / 22.81 / 34.63 | 61.18 / 60.38 / 132.08 | 167 / 169 / 224 |

- [Winograd](../../../src/Maomi.LLM.Runtime.Vision.Yolo/YoloV8Winograd.cs) 在 AVX-512 上让两组输出通道共享输入广播。前后层之间只清零后续 3×3 卷积需要的边界，各线程按所负责的行执行清零，并缩短等待。
- 新版 Windows 9 轮中 7 轮超过 60 FPS，另两轮为 40.33、37.51 FPS，平均忙核只有 2.12 和 2.00。补测三轮分别为 61.62、62.04、60.78 FPS。Linux 6 轮中有 3 轮快于旧版，最高 54.76 FPS。两台机器均有后台工作，未锁频，短测尚不能证明持续 60 FPS。
- Windows 900 张和 Linux 600 张回放合计 7,635 个框，新旧坐标与置信度全部相同。ORT 的框均能匹配，最小 IoU 为 0.9999889。另在 Windows 每轮抽查 5 张图的完整原始张量，共 45 份逐字节一致。[逐轮框校验](yolo.csv)

## 复测

沿用[平台准备](../platforms/README.md)与[第三轮](../round3/README.md)的冻结输入。每次实验使用空目录。基线取 `8b9c816`，视觉、翻译、OCR 候选分别在 `569d89f`、`cebd875`、`eb97b97` 的源码下构建。后续公共内核的首次 JIT 标注用于 OCR，YOLO 和翻译均关闭分层编译。构建使用 `-c Release -f net11.0`，Linux 用 `dotnet publish -r linux-x64 --self-contained true`。

Windows 的实验目录为 `$r = "G:/community-cpu-1227/r7/win"`。在 base 和 candidate 下分别构建 [OCR Runner](../../OcrCpu/Runner)、[VisionCpu](../../VisionCpu) 和翻译，输出到 ocr、vision 和 bin。翻译使用 [round10 的 build](../../Translation.Cpu/round10/replay.py) 生成驱动，从对应版本引用 src。Linux 使用同样的驱动与编译开关，目录名 bin 改为 mt。分块复测用另一份 candidate，单独将 [DecoderBatch.cs](../../../src/ModelKernels/DecoderBatch.cs) 的 BlockTokens 设为 16 并只重建 M2M100 模块，将 DLL 覆盖到副本。两端都把这个对照副本放在 final 目录，CSV 以 block16 标识。

~~~powershell
python -B benchmarks/CommunityCpu/round7/windows_mt.py $r
python -B benchmarks/CommunityCpu/round7/blocks.py $r
foreach ($batch in "tiny-a","tiny-b") {
    python -B benchmarks/OcrCpu/tiny4/measure.py "$r/candidate/ocr/Runner.dll" "$r/$batch" --base "$r/base/ocr/Runner.dll"
}
$old = "$r/base/vision/Maomi.LLM.VisionCpu.dll"
$new = "$r/candidate/vision/Maomi.LLM.VisionCpu.dll"
python -B benchmarks/VisionCpu/round5/measure.py "$r/yolo" --old $old --new $new
python -B benchmarks/VisionCpu/round4/measure.py "$r/repeat" --old $old --new $new
~~~

Linux 放入 [linux.py](../platforms/linux.py)、[linux_det.py](../platforms/linux_det.py)、[blocks.py](blocks.py)，将 [OCR 参考脚本](../../OcrCpu/reference/run.py) 复制为 det/ort.py。在 linux.py 中的 TRANSLATIONS 相对路径放入三款 FP32 权重和配套文件，同时放入转换后的 CT2 目录、translation/conversion 下的转换凭据和原模型的分词文件。以下命令按顺序执行。

~~~bash
python3.12 -B linux.py --filtered-base --candidate candidate --out measured --tasks yolo
python3.12 -B linux.py --filtered-base --candidate candidate --out reverse --reverse --tasks yolo
python3.12 -B linux.py --filtered-base --candidate candidate --out mt7 --tasks marian small100 m2m100
python3.12 -B linux_det.py
python3.12 -B blocks.py
~~~

把 Linux 侧的 base、candidate、final 中的 mt 程序集及 measured、reverse、mt7、detected、blocks 结果目录放到 `G:/community-cpu-1227/r7/linux`，其中 detected/check 下的原始图可留在测量端。运行 `python -B benchmarks/CommunityCpu/round7/aggregate.py` 核对结果并重建 CSV。Runtime 完整测试 345/345 通过，M2M100 并行及最大工作区测试通过。Tiny、YOLO、Marian 与 M2M100 均通过 .NET 8、9、10、11 的 Release 构建。
