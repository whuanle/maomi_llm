# 第九轮 CPU 实测 · 翻译峰值内存、长句延迟和 YOLOv8n

2026 年 12 月 28 日。Windows 11 使用 i5-13600KF，Ubuntu 使用 Ryzen 7 8745H。两机均固定逻辑处理器 0、2、4、6，.NET 11 Release。每台机器串行计时，旧版、新版和社区引擎轮换执行顺序。三方共 99 个进程，另有 12 个进程对比 M2M100 会话调度。每进程预热后回放 100 个样本，合计 11,100 次，含重复输入。[逐轮数据](rounds.csv) · [各列中位数](medians.csv)

八组同机三方对照中，新版吞吐和每条 CPU 耗时均领先社区 8 组，P95 领先 7 组，峰值内存领先 6 组。Windows M2M100 的 P95 高于 CTranslate2，Linux 的 Marian 和 SMALL-100 峰值内存高于 CTranslate2。

以下三方表每格依次为**第八轮合并版 / 第九轮候选 / 社区**。各列独立取轮间中位数。吞吐按整轮成功数除以墙钟时间，P95 取每轮第 95 个有序延迟，CPU 按进程所有线程耗时除以成功数。CT2 的首次推理统计首批八句，Maomi 统计单句，首条数据只在同一引擎内部比较。两机均有后台工作且未锁频，接近的数值需要结合逐轮变化判断。

## P0 · 翻译内存

| 平台与模型 | 峰值 MiB | 较旧版节省 MiB | 加载 ms |
|---|---:|---:|---:|
| Windows Marian | 427 / 420 / 550 | 7 | 148.79 / 149.88 / 295.50 |
| Windows SMALL-100 | 1617 / 1443 / 2179 | 175 | 1170.34 / 1177.09 / 986.70 |
| Windows M2M100-418M | 2535 / 1836 / 3380 | 699 | 618.74 / 689.64 / 1439.74 |
| Linux Marian | 449 / 442 / 393 | 7 | 135.19 / 120.94 / 170.67 |
| Linux SMALL-100 | 1639 / 1471 / 1411 | 168 | 967.82 / 951.51 / 518.57 |
| Linux M2M100-418M | 2550 / 1895 / 2039 | 655 | 495.19 / 503.07 / 745.68 |

- Windows 取进程峰值工作集，Linux 取峰值 RSS，差值按未取整结果计算。Linux M2M100 从比 CT2 多 511 MiB 变为少 143 MiB，Marian 和 SMALL-100 仍分别多 49 和 60 MiB。Windows M2M100 加载增加 71 ms。[各阶段内存与分配](process-memory.csv)
- [解码器权重](../../../src/Maomi.LLM.Runtime.Translation.M2M100/M2M100PackedProjection.cs)通过同一模型文件的[临时只读视图](../../../src/Maomi.LLM.Runtime/Memory/WeightMapping.cs)打包，每个矩阵处理完即释放。两款多语模型对应的原始 FP32 矩阵分别为 168 和 672 MiB。创建临时视图失败时用原映射，无法无损打包的权重仍可按 FP32 读取。共享词表继续使用原映射。
- [会话 KV 缓存](../../../src/Maomi.LLM.Runtime/State/KvCache.cs)将 256 KiB 至 16 MiB 的块放在连续原生内存，重置或回滚时先清零并释放丢弃的块，再退还预算。保留块仍由会话计费。[工作队列](../../../src/Maomi.LLM.Runtime/Inference/InferenceRuntime.Execution.cs)在任务让出时复用原节点。Windows M2M100 每 100 句的累计托管分配从 415.58 降至 45.79 MiB，Linux 从 388.06 降至 19.22 MiB。部分分配转到原生内存，实际节省量以进程峰值为准。
- 另用 Linux 第 0 轮输入试验将词表索引构建也改为临时视图。Marian、SMALL-100、M2M100 的加载后 RSS 约为 108、300、563 MiB，推理峰值回升至 433、1474、1648 MiB。SMALL-100 在推理期间重新访问了大量权重。该方案只做过一次筛查，未纳入正式候选或表内计数。

## P1 · 翻译吞吐与慢请求

英译中使用 FLORES-200 dev 100 句，另用 10 句预热。FP32、贪心解码、上限 160 词元。Maomi 通过 FilteredAdapter 运行，八路闭环请求共享四个计算许可，Marian 使用共享 Runtime，两款多语模型使用独立 Runtime。CTranslate2 4.9.3 使用单实例、四线程、每批八句。计时包括排队、分词、编码、解码和译文交付。Windows M2M100 按正反顺序各三轮，其余各三轮。

| 平台与模型 | 句/s | P95 ms | CPU ms/句 |
|---|---:|---:|---:|
| Windows Marian | 38.69 / 40.86 / 29.90 | 336.72 / 343.35 / 352.39 | 99.53 / 94.53 / 132.66 |
| Windows SMALL-100 | 12.67 / 12.74 / 8.58 | 1044.00 / 1018.77 / 1159.52 | 303.28 / 301.41 / 458.75 |
| Windows M2M100-418M | 6.26 / 6.26 / 4.67 | 2151.35 / 2155.05 / 2086.71 | 613.20 / 606.17 / 835.63 |
| Linux Marian | 42.12 / 44.58 / 23.24 | 322.01 / 300.00 / 428.24 | 90.92 / 87.28 / 172.04 |
| Linux SMALL-100 | 10.79 / 10.62 / 5.15 | 1214.60 / 1286.59 / 1845.55 | 282.23 / 283.44 / 775.72 |
| Linux M2M100-418M | 5.61 / 5.58 / 3.37 | 2415.20 / 2541.00 / 2722.53 | 569.52 / 576.64 / 1186.35 |

- Windows Marian 超过 37 句/s，P95 仍高于 334 ms 目标。SMALL-100 低于 1020 ms。M2M100 的[三行 AVX2 投影](../../../src/Maomi.LLM.Runtime.Translation.M2M100/CompactDecoderProjection.Vocabulary.cs)让 JIT 把激活加载并入 FMA，减少累加器写栈。整句 CPU 时间下降 1.1%，P95 较旧版增加 3.71 ms，比 CT2 多 68.35 ms，高于 1992.75 ms 目标。
- M2M100 每轮有 19 句生成超过 40 个词元。Windows 新旧两版六轮最慢的 60 条都属于这一组，整批交付的 CT2 有 18 条。长句延迟中位数为 1859.69 / 1825.90 / 1773.71 ms。P99 为 2563.37 / 2567.47 / 2086.72 ms，每轮只取 100 句。[慢请求明细](windows-tail.csv)
- Linux SMALL-100 的吞吐、P95 和每句 CPU 时间三轮均落后旧版。SMALL-100 和 M2M100 的吞吐较旧版分别下降 1.6% 和 0.6%，P95 增加约 72 和 126 ms。两者峰值分别降低 168 和 655 MiB。上述数据来自合并候选，包含权重、KV、调度与投影多项变化。

### M2M100 的调度开销

在同一候选上再做三轮交错试验。每格为**八个独立 Runtime / 一个 Runtime 配四个专用工作线程**。两种配置都跑八个独立会话，仍用四个计算许可，按相同输入逐条核对输出。该试验单独计时，不参与三方排名。[复测脚本](scheduling.py)

| 平台 | 句/s | P95 ms | CPU ms/句 | 平均忙核 | 峰值 MiB |
|---|---:|---:|---:|---:|---:|
| Windows | 6.25 / 6.28 | 2102.00 / 2119.89 | 619.53 / 620.47 | 3.85 / 3.81 | 1840 / 1839 |
| Linux | 5.63 / 6.15 | 2433.88 / 2196.00 | 577.78 / 636.40 | 3.25 / 3.95 | 1894 / 1907 |

Linux 共享调度三轮均提高吞吐、缩短 P95，吞吐中位数增加 9.3%，代价是每句 CPU 时间增加 10.1%。Windows 两种配置吞吐接近，切换后 P95 增加 17.89 ms。业务可通过现有的 [CreateM2M100TranslationSession](../../../src/Maomi.LLM.Runtime.Translation.M2M100/README.md) 在同一 Runtime 下创建多个会话。

## P2 · YOLOv8n

单会话、四线程。每轮读取 100 张 COCO JPEG，经 Skia 解码、缩放补边至 640×640、推理、筛选并输出检测框。置信度阈值 0.25，IoU 阈值 0.45，社区对照为 ONNX Runtime .NET 1.23.2。Windows 两批按相同方向轮换，Linux 正反序各三轮。

| 平台 | FPS | P95 ms | CPU ms/张 | 峰值 MiB |
|---|---:|---:|---:|---:|
| Windows | 60.23 / 61.32 / 37.46 | 18.07 / 17.68 / 31.12 | 55.78 / 54.69 / 106.02 | 149 / 149 / 189 |
| Linux | 51.74 / 55.74 / 30.31 | 24.33 / 22.44 / 34.61 | 59.27 / 56.91 / 131.90 | 167 / 169 / 224 |

- [AVX2 SiLU](../../../src/Maomi.LLM.Runtime.Vision.Yolo/YoloV8Convolution.cs) 将极值处理移到单独的指针分支，常见路径减少寄存器写栈。[AVX-512](../../../src/Maomi.LLM.Runtime.Vision.Yolo/YoloV8Convolution.Avx512.cs) 一次处理 16 通道，超界时仍按两组 8 通道分别处理。
- Windows 六轮达到 60.02–61.91 FPS，五轮快于旧版。Linux 中位数提高 7.7%，四轮快于旧版，范围 47.84–58.56 FPS，仍未达到 60。单轮只包含 100 张，持续视频吞吐有待长测。
- 两端共 1,200 张回放、6,108 个检测框，新旧坐标与置信度一致，ORT 全部匹配，最低 IoU 为 0.9999889。[框校验](yolo.csv)
- 计时外逐平台复查三份各 100 张的列表，合计 280 张不同的图。每台机器的 368,640,000 个输入浮点数和 211,680,000 个原始预测浮点数，同机新旧版本均逐字节相同。三组输入的摘要跨平台一致，第二组 test1 的原始输出摘要在两台机器之间有差异。[张量摘要](tensors.csv)

## 验证和复测

- 三方翻译共 6,300 条，逐句校验译文、生成 ID、源及输入长度、生成长度、触顶标志。调度补测另有 1,200 条与已核验候选一致。计算许可峰值至多四，卸载后预算归零。[三方逐轮校验](translation.csv)
- Windows CoreOnly 211/211、Runtime 346/346 通过。M2M100 并行投影、最大工作区和两款真模型开关 VNNI 的取消、同伴请求、强制结束、重试与卸载均通过。YOLO 的默认与真模型内核测试在两台机器上通过，另测有无残差和开关 AVX-512 的极值面板。Runtime、Marian、M2M100 和 YOLO 均通过 .NET 8–11 Release 构建。
- 按[第七轮复测](../round7/README.md)准备同一组权重、输入与驱动。根目录改为 `G:/community-cpu-1227/r9`。基线为 `d6fefed`，YOLO 候选为 `27f6ae7`，翻译候选为 `6bfb5b8`。各版本在独立目录构建。Windows 使用 `dotnet build`，Linux 使用 `dotnet publish -r linux-x64 --self-contained true`，均指定 `-c Release -f net11.0`。翻译使用 [round10 驱动](../../Translation.Cpu/round10/replay.py)切换到 FilteredAdapter。运行时关闭分层编译。
- Windows 执行第七轮的 VisionCpu round5/measure.py 和 windows_mt.py。随后用本目录的 `python -B scheduling.py G:/community-cpu-1227/r9/win` 和 `python -B tensors.py G:/community-cpu-1227/r9/win G:/maomi-vision/artifacts`。在 Linux 实验根目录执行第七轮两条 YOLO 命令和翻译命令，将 mt7 改为 mt9。随后运行 `python3.12 -B scheduling.py .` 和 `taskset -c 0,2,4,6 python3.12 -B tensors.py . .`。
- [Linux 内存筛查](memory-probes.csv)用第 0 轮各回放一次，单独记录 900 条，未计入正式进程数。base 取第八轮合并版，kv 仅加入 `ab2f5a1`，vocab 在本轮翻译候选上将 [VocabularyFilter.Create](../../../src/ModelKernels/VocabularyFilter.cs) 中构建词表索引的读取换为 WithTransientTensorBytes。将三个版本分别放在 base、kv、vocab 下。在 Linux 根目录运行下列脚本，完成后带回 Linux 的 measured、reverse、mt9、scheduling、probe、tensors.csv 和对应程序集，在 Windows 执行 [report.py](report.py) 重建表格。

~~~python
from linux import Path, TRANSLATIONS, run

for engine in ("base", "kv", "vocab"):
    for family in TRANSLATIONS:
        dest = Path("probe") / engine / family
        dest.mkdir(parents=True)
        run(family, engine, 0, dest, filtered_base=True)
~~~
