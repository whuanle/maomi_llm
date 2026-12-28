# 第十轮 CPU 实测 · 翻译尾延迟、词表驻留与 YOLOv8n 长测

2026 年 12 月 28 日，Windows 11 使用 i5-13600KF，Ubuntu 使用 Ryzen 7 8745H。两台机器各固定逻辑处理器 0、2、4、6，使用 .NET 11 Release，关闭分层编译。每台机器串行计时，引擎轮换先后顺序。机器有后台负载，未锁频。

每轮 100 条的八组同机对照中，Maomi 候选的吞吐、单位 CPU 时间、P95 和进程峰值的轮间中位数均领先同期社区引擎。Windows M2M100 的 P95 只领先 26.87 ms，Linux SMALL-100 的峰值只低 18.53 MiB。另跑每轮 1000 张的 Linux YOLO，常规解码的进程峰值反而高于 ONNX Runtime。

下表三方数值均按**第九轮合并版 / 第十轮候选 / 社区引擎**排列。每列独立取各轮中位数。吞吐取成功数除以整轮墙钟时间，单位 CPU 时间按所有线程的进程 CPU 时间分摊，P95 取各轮排序后第 95 或 950 个样本。Windows 峰值为工作集，Linux 为 RSS。[逐轮数据](rounds.csv) · [中位数和范围](medians.csv)

## P0 · M2M100 长句与翻译延迟

FP32 英译中，FLORES-200 dev 同一组 100 句，另用 10 句预热。贪心解码，最多生成 160 个词元。Maomi 使用 FilteredAdapter，八路闭环请求、四个计算许可，Marian 共享 Runtime，两款多语模型使用独立 Runtime。CTranslate2 4.9.3 为单实例、四线程、每批八句。耗时包括排队、分词、编码、解码和译文交付。Windows M2M100 正反序各三轮，其余翻译各三轮。

| 平台与模型 | 句/s | P95 ms | CPU ms/句 |
|---|---:|---:|---:|
| Windows Marian | 41.31 / 40.66 / 29.69 | 319.25 / 319.11 / 358.40 | 93.28 / 94.06 / 131.56 |
| Windows SMALL-100 | 13.31 / 13.11 / 8.42 | 983.06 / 1004.83 / 1148.33 | 284.38 / 289.06 / 465.31 |
| Windows M2M100-418M | 6.22 / 6.35 / 4.58 | 2154.61 / 2092.38 / 2119.25 | 612.42 / 600.78 / 852.34 |
| Linux Marian | 43.96 / 42.56 / 22.97 | 306.71 / 311.99 / 430.15 | 87.90 / 90.51 / 173.90 |
| Linux SMALL-100 | 10.87 / 10.35 / 5.16 | 1228.85 / 1271.54 / 1834.78 | 283.47 / 303.77 / 774.85 |
| Linux M2M100-418M | 5.69 / 5.75 / 3.41 | 2368.73 / 2345.00 / 2676.05 | 571.33 / 575.83 / 1172.68 |

- [CPU 调度器](../../../src/Maomi.LLM.Runtime/Execution/CpuScheduler.cs)有 N 个空闲许可时，为队首 N 个等待者预留位置。它们可以按实际唤醒顺序执行。只有一个空位时仍按顺序进入。每张票单独唤醒的试验在 Linux 加快，Windows 两轮都变慢，已舍弃。[配对筛查](probes.csv)
- [M2M100](../../../src/Maomi.LLM.Runtime.Translation.M2M100/M2M100Model.Batch.cs)在解码积压时允许强制语言首步加入普通解码组。首步写回各自的 KV 并使用各自的语言 ID，跳过选词。强制结束仍走独立路径。
- Windows M2M100 的 P95 六轮中五轮低于旧版，四轮低于 CT2，距内部目标 1992.75 ms 还有 99.63 ms。P99 为 2502.34 / 2552.03 / 2119.25 ms。每轮有 19 句生成超过 40 个词元，新版六轮最慢的 60 条都在这组，长句延迟中位数为 1838.26 / 1818.46 / 1816.50 ms。CT2 整批交付，批内多条延迟接近。每轮样本仅 100 条。[分轮慢请求](windows-tail.csv)
- Windows Marian 和 SMALL-100 的 P95 均低于 334 ms 和 1020 ms 目标。相对旧版，两个模型在 Windows 吞吐分别回退 1.6% 和 1.5%，在 Linux 分别回退 3.2% 和 4.8%。Linux SMALL-100 的 CPU 时间增加 7.2%，P95 增加 42.69 ms。Linux M2M100 的吞吐增加 1.1%，CPU 时间增加 0.8%。

## P1 · 翻译峰值与加载

| 平台与模型 | 峰值 MiB | 较旧版节省 MiB | 加载 ms |
|---|---:|---:|---:|
| Windows Marian | 420 / 315 / 550 | 105 | 146.34 / 163.60 / 301.64 |
| Windows SMALL-100 | 1443 / 1062 / 2179 | 381 | 1191.60 / 1242.71 / 1015.06 |
| Windows M2M100-418M | 1838 / 1373 / 3380 | 465 | 692.31 / 743.71 / 1458.56 |
| Linux Marian | 439 / 345 / 393 | 94 | 133.02 / 140.32 / 172.09 |
| Linux SMALL-100 | 1473 / 1392 / 1411 | 81 | 966.93 / 986.46 / 538.10 |
| Linux M2M100-418M | 1893 / 1688 / 2039 | 206 | 524.40 / 590.43 / 741.56 |

三款模型用临时只读视图构建[词表索引](../../../src/ModelKernels/VocabularyFilter.cs)。Marian 和 SMALL-100 还通过 [PreferSparseTensorReads](../../../src/Maomi.LLM.Runtime/Extensibility/ModelLoadContext.cs) 提示共享词表会被稀疏读取。[映射](../../../src/Maomi.LLM.Runtime/Memory/WeightMapping.cs)在 Linux 累计至少 32 次借用，其他平台至少 1024 次，等所有在途读者退出再回收。重叠读取会推迟回收。新视图创建失败时读取原映射，最终候选按原 FP32 权重复算。

Windows Marian 在 128 次回收的单轮试验只跑到 35.77 句/s，延长到 1024 次后为 40.57 句/s。Linux Marian 的对应峰值为 390 和 406 MiB，缩短到 32 次后为 363 MiB。Linux SMALL-100 的独立 32 次筛查峰值为 1434 MiB，高于正式三轮的 1386–1394 MiB，优势会随运行条件变化。六组加载时间都比旧版长，增加约 7–66 ms。CT2 首次推理计首批八句，Maomi 计单句。[分阶段内存](process-memory.csv)

## P2 · YOLOv8n

四线程、单会话，输入来自 COCO，每轮预载压缩 JPEG，计时包括 Skia 解码、缩放补边到 640×640、模型推理和检测框输出。置信度 0.25，IoU 阈值 0.45。社区对照为 ONNX Runtime .NET 1.23.2。Windows 同方向轮换两批，Linux 正反序各三轮。

| 平台与样本 | FPS | P95 ms | CPU ms/张 | 峰值 MiB |
|---|---:|---:|---:|---:|
| Windows 100 张 | 61.74 / 60.87 / 37.85 | 17.75 / 17.84 / 30.64 | 54.92 / 55.08 / 103.36 | 149 / 149 / 190 |
| Linux 100 张 | 53.67 / 52.31 / 29.74 | 22.34 / 23.53 / 35.16 | 57.37 / 57.72 / 134.49 | 168 / 167 / 222 |
| Linux 1000 张 | 55.67 / 56.52 / 29.66 | 21.89 / 21.49 / 35.78 | 57.19 / 57.08 / 134.86 | 660 / 660 / 580 |
| Linux 1000 张，复用缓冲区 | 57.13 / 54.44 / 29.75 | 21.80 / 22.98 / 35.85 | 56.87 / 56.70 / 134.45 | 270 / 270 / 338 |

候选在 AVX-512 上尝试向量化 Winograd 变换，并让直接卷积的相邻输出块共用输入。两台机器的百张吞吐均回退。Linux 千张常规解码快 1.5%，复用缓冲时慢 4.7%。最终撤下两项卷积改动，保留跨指令集和边界形状回归测试。[千张逐轮数据](long-rounds.csv) · [千张中位数](long-medians.csv)

### 最终保留版本复测

恢复第九轮卷积内核，搭配本轮 Runtime，在每个配置下独立启动三个进程。下表只列最终版。社区参考值取自上方三方轮换实验，补测时段与三方实验不同。[逐轮数据](retained-rounds.csv) · [中位数](retained-medians.csv)

| 平台与样本 | FPS 中位数（范围） | P95 ms | CPU ms/张 | 峰值 MiB |
|---|---:|---:|---:|---:|
| Windows 100 张 | 60.84（60.59–61.42） | 18.00 | 54.84 | 149 |
| Linux 100 张 | 59.13（47.74–59.35） | 20.25 | 55.32 | 170 |
| Linux 1000 张 | 56.79（56.36–57.30） | 21.38 | 56.70 | 662 |
| Linux 1000 张，复用缓冲区 | 53.83（53.22–57.31） | 23.05 | 56.93 | 271 |

Linux 千张常规解码的峰值比 ORT 的 580 MiB 高约 82 MiB。使用 [VisionCpu 已有的 DecodeInto 入口](../../VisionCpu/Program.cs)，每个工作线程在计时前准备 16 MiB RGB 缓冲区，供后续图片反复使用。两种引擎在千张计时段内的累计托管分配都从约 779 MiB 降到 0.56 MiB。最终版复用时峰值比常规解码低 391 MiB，吞吐低 5.2%。进程峰值还包含预载 JPEG、引擎和预热。三种 Linux 配置均未达到 60 FPS。千张回放每轮持续约 18 秒，无法据此推算摄像头持续运行的内存上限。

## 正确性与测试

- 三方短测共 99 个进程、9,900 次推理，其中翻译 6,300 句、视觉 3,600 张。翻译逐句对照冻结结果，译文、生成 ID、生成长度、触顶标志、源长度和输入长度全部一致。Maomi 计算许可峰值至多四，卸载后预算归零。独立调度和映射筛查另有 32 个进程、3,200 句。[翻译校验](translation.csv) · [筛查数据](probes.csv)
- 三方百张测试共 1,200 个图像对照位置，6,108 个框。候选与旧版框坐标和置信度一致，ORT 全部匹配，最低 IoU 为 0.9999889。计时外逐平台检查三份百张列表，同机新旧输入和原始预测逐字节一致。两台机器的 test1 原始预测摘要不同。[框校验](yolo.csv) · [张量摘要](tensors.csv)
- 千张三方测试共 18 个进程、18,000 张回放，重复使用同一组 1,000 张不同图片。每轮 4,953 个框全部匹配，ORT 最低 IoU 为 0.999985。保留版本另测 12 个进程、6,600 张，逐张文件名和完整检测框与常规解码基线一致。[千张框校验及分配量](long-yolo.csv)
- Windows Runtime 347/347、CoreOnly 212/212 通过。Linux Runtime 内存 18/18、CPU 调度 14/14 通过。M2M100 通过并行投影、最大工作区、四种目标语言混合解码与两款实模开关 VNNI 的取消、同伴请求、强制结束、重试和卸载测试。两端通过 YOLO 默认与实模内核测试，Linux 另验证 AVX2 与 AVX-512 分片及尾部一致。Runtime、Marian、M2M100 和 YOLO 均通过 .NET 8–11 Release 构建。

## 复测

1. 按[第七轮](../round7/README.md)准备相同的模型、转换凭据、驱动与输入。实验根目录为 `G:/community-cpu-1227/r10`，分为 win 和 linux。基线 base 为 `e91303c`，候选 candidate 为 `000ee04`，最终版 final 为 `b26a82b`。候选与最终版的翻译和共享 Runtime 生产源码相同。[程序集 SHA-256](assemblies.csv)
2. Windows 使用 `dotnet build`，Linux 使用 `dotnet publish -r linux-x64 --self-contained true`，均指定 `-c Release -f net11.0`。用 [FilteredAdapter 驱动](../../Translation.Cpu/round10/replay.py)分别引用对应版本源码。base 和 candidate 下翻译放入 Windows 的 bin 或 Linux 的 mt，视觉放入 vision。final 只构建 vision。
3. Windows 将第七轮的 `$r` 改为 `G:/community-cpu-1227/r10/win`，执行 [windows_mt.py](../round7/windows_mt.py) 和 [VisionCpu round5/measure.py](../../VisionCpu/round5/measure.py) 的命令。再执行 `python -B benchmarks/CommunityCpu/round9/tensors.py $r G:/maomi-vision/artifacts` 和 `python -B benchmarks/CommunityCpu/round10/final_yolo.py $r`。
4. 在 Linux 实验根目录执行第七轮 [linux.py](../platforms/linux.py) 的 measured、reverse 和翻译命令，将翻译输出目录改为 mt10。把 [tensors.py](../round9/tensors.py)、[long_yolo.py](long_yolo.py)、[final_yolo.py](final_yolo.py) 放在 linux.py 旁。将 test0.txt 与 warm0.txt 放入 coco-long，列表对应的 1,000 张测试图及预热图放在 coco-long/val2017。依次执行 `taskset -c 0,2,4,6 python3.12 -B tensors.py . .`、`python3.12 -B long_yolo.py`、`python3.12 -B final_yolo.py .`。
5. 调度筛查用 M2M100 的第 0、1 轮，第二轮倒序。gates 对照 base 和 gate（`fbc3d19`），reservations 对照 base 和 slots（`e71c9dc`）。sparse 用 Marian 和 SMALL-100 的第 0 轮，依次测 base、n128、n1024，Linux 另测 n32 和 n8。n128 为 `5a9aff2`，其余 n 版本仅调整 ReadsPerView 的值。逐组用 Windows 的 replay.run 或 Linux 的 linux.run 执行 FilteredAdapter，输出到 `组名/模型名/版本-轮次`。n128 的结果目录沿用 candidate-0，程序集存放在 n128。
6. 将 Linux 程序集、mt10、measured、reverse、long、reuse、retained、gates、reservations、sparse 和 tensors.csv 带回 linux 目录。在 Windows 仓库根执行 `python -B benchmarks/CommunityCpu/round10/audit_runs.py`，从原始结果核验并重建表格。
