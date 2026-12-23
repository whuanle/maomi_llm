# 视频解码与 YOLO 端到端实测

[第二轮实测](../VisionCpu/ROUND2.md#从文件到直播)补充[等价中心采样](round2-sampling/README.md)、Windows 04 长测、AMD 九路 10 分钟回放，以及 9 路和 10 路的同步与错峰对照。下文保留首轮测量。

2026-12-23，YOLOv8n FP32，输入 640×640，批大小 1。Windows 四个性能核处理同一段 1080p 文件，三轮全帧检测中位数从 5.05 提高到 54.99 FPS。Linux 四个物理核回放一路 1080p30，十分钟内解码 17,999 帧、输出 17,993 帧，平均 29.986 FPS。文件吞吐、在线输出率与覆盖率分别统计。

## 一帧从哪里开始计时

~~~mermaid
flowchart LR
  A[文件或 RTSP/TCP] --> B[解复用与完整解码]
  B --> C{校验 AVFrame 和 PTS}
  C -->|跳过| D[释放解码帧引用]
  C -->|命中| E[预留 RGB 帧和字节容量]
  E --> F[swscale 转 RGB24]
  F --> G[受限队列]
  G --> H[借用 ImageView]
  H --> I[Letterbox 及 FP32 NCHW]
  I --> J[YOLO 推理与 NMS]
  J --> K[映射至显示坐标并交付]
  K --> L[归还帧缓冲区]
~~~

FFmpeg 通过预编译原生库解码，生产调用直接进入 libavformat、libavcodec 和 libswscale。每帧先校验解码状态、尺寸、采样宽高比、指针和时间戳，再按媒体时间采样。保持参考帧解码，未命中的帧在 RGB 转换前释放。无 PTS 的输入使用原有的到达时间采样。普通 `ReadAsync` 调用者仍能读取每帧。重连按连接代次重新建立采样时钟和几何信息。

离线队列满时阻塞，实时队列仅在有后继候选时淘汰旧帧。默认排队 1 帧、总持有 32 MiB、最长帧龄 750 ms。会话按实际 RGB 长度预留。1920×1080×3 每帧 6,220,800 字节，排队 1 帧再处理 1 帧实测峰值 12,441,600 字节，排队 4 帧时峰值 31,104,000 字节。每个解码器最多留存两块闲置缓冲，额外 64 字节 SIMD 尾部只供内部使用。持有字节计数涵盖活动帧，进程工作集另含闲置池、模型、原生解码面和运行时。共享模型，每路独立会话、队列与连接，解码线程每路 1 个。

- **计时范围**　预编译库初始化、模型加载及 3 次预热单列。墙钟从打开媒体前开始，覆盖拉流、探测、解码、转换、排队、检测、事件记录和释放。4P 文件全帧优化版三轮中位初始化 150.2 ms，加载 125.8 ms，首次预热 48.3 ms，打开 35.8 ms。
- **覆盖率**　全帧覆盖取输出数除以已解码帧数，选中覆盖取输出数除以命中采样帧数。还需核对实际发送速率，TCP 背压会同时压低发送与解码。计时结束时尚未交付的帧在核账时单列。去首秒速率按墙钟第 1 秒后输出数除以剩余秒数，短测会受突发和边界影响。
- **延迟**　同机发送端在写入前取 `perf_counter_ns`，接收端在交付时取 `Stopwatch.GetTimestamp`。按通道、连接代次和 90 kHz RTP 时间戳关联，时差包含 TCP、探测、解码和检测。早期 E4 记录点在发送完成后。RGB 帧龄从转换完成算至结果交付。PTS 只用于媒体排序与匹配。没有摄像头采集时钟。库内 `GetLatencyStatistics()` 使用最近 512 个样本，报告对本轮全部事件按最近秩计算分位数。
- **资源**　平均核数为进程 CPU 秒数除以墙钟秒数，排除外部推流器。多路 CSV 中各路重复记录同一进程的 CPU 和内存。阶段耗时含等待，可与其他阶段重叠。纯 CPU 成本只在进程级测量，阶段墙钟之和无法推算单帧延迟。

## 离线文件

Windows 10.0.26300、.NET 11.0.0、i5-13600KF，固定逻辑处理器 0、2、4、6，推理并行度 4。MOT17-03-SDP-1080p.mp4，180 帧 H.264，三轮交替基线与优化版的顺序。表中各列取三轮中位数。`base` 对应优化前工作区的冻结副本，基于 `39cc476c` 并含当时已有的未提交改动，`w4` 同时含图片、推理和视频改动，整体 10.89 倍加速包含三者贡献。优化后全帧三轮 54.99、27.36、57.63 FPS，保留了慢轮。各批二进制记录在 [builds.json](results/builds.json)。

|版本及采样|解码 / RGB / 输出|墙钟秒|CPU 秒|分配 MiB|峰值工作集 MiB|框数|
|---|---:|---:|---:|---:|---:|---:|
|基线全帧|180 / 180 / 180|35.641|74.66|56.02|322.94|5,007|
|优化全帧|180 / 180 / 180|3.273|12.09|31.48|311.35|5,007|
|基线每秒 5 帧|180 / 180 / 30|5.987|12.69|95.61|354.82|835|
|优化每秒 5 帧|180 / 30 / 30|0.690|2.41|31.02|312.00|835|

全帧每输出帧的读包及解码、RGB 转换、预处理、推理、后处理分别由 2.789、0.733、1.489、195.172、0.828 ms 变为 2.432、0.565、0.355、17.072、0.234 ms。优化版 5 FPS 路径的 RGB 写入减少约 890 MiB，每帧按一次整帧写入估算。独立阶段复测如下，每列都是从文件开始的累计吞吐。

|源尺寸|交付 RGB FPS|交付 Tensor FPS|完整检测 FPS|输出 RGB 尺寸|
|---|---:|---:|---:|---|
|1280×720|681.82|565.23|59.01|1280×720|
|1920×1080|322.72|289.00|57.48|1920×1080|
|2560×1440|111.97|107.75|54.10|1920×1080|
|3840×2160|70.79|68.64|50.04|1920×1080|
|1920×1080，提前缩放|279.08|265.40|57.71|640×360|

默认 FFmpeg 上限为 1920×1080、单帧 16 MiB。1440p 和 2160p 由 1080p 源重新放大编码，适合作为解码压力样本。提前缩放由 swscale 执行，全帧框数变为 4,993，标注回归也出现偏差。

![文件到检测框的三轮中位吞吐](results/video-fps-zh.svg)

相同文件和 CPU 上，FFmpeg 7.1 CLI 纯解码、转 RGB、缩至 640×360 再转 RGB 为 444.44、411.90、442.26 FPS，使用 `-benchmark` 内部时钟。PyAV 17.0.1 纯解码、转 RGB 为 442.74、232.70 FPS，OpenCV 4.11.0 输出 BGR 为 205.20 FPS。运行时使用 FFmpeg 7.1.1，PyAV 内置不同版本的 libav 组件。各实现的内存交付、日志和进程启动范围有差异。

PyAV + ORT 1.20.1 为 28.84 FPS，PyAV + OpenVINO 2026.5.1 为 35.65 FPS，均用相同 ONNX 文件，输出 5,007 框。ORT 关闭空转，OpenVINO 使用 FP32、LATENCY、单流，每个引擎 4 线程。OpenCV + Ultralytics 8.3.85 + Torch 2.6.0 CPU 使用对应 .pt、正方形输入，28.73 FPS，4,719 框。该组合的解码颜色顺序、预处理和框数存在差异。Windows 环境缺少 GStreamer，Linux 复测见 [VisionCpu 的 GStreamer 对照](../VisionCpu/README.md)。逐轮数据见 [reference.csv](results/reference.csv)，库和模型版本见 [versions.json](results/versions.json)。

## 标注、帧序和坐标

[数据清单](results/manifest.json) 含下载地址、归档及视频 SHA-256、序列名、原始尺寸、编码参数、标签和数据集条款入口。取 MOT17 与 MOT15 的 24 个独立片段共 3,060 原始帧，另编码 16 个尺寸版本。13 段含标注。MOT17-02 与 ETH-Sunnyday 留作调试，按 [固定顺序](results/order.json) 对其余 22 段做一次正确性回归。H.264 MP4 和 H.265 MKV 覆盖不同 GOP、B 帧与源帧率。全帧解码和输出均为 2,796，5 FPS 采样后转换和输出均为 660。媒体需按各序列条款自行获取，仓库只含清单、脚本和汇总。

六段 MOT17 有效行人标注筛 `mark=1`、`class=1`，检测取 COCO 类 0、置信度 ≥ 0.25、NMS IoU 0.45、每帧最多 300 框。按置信度与未匹配真值贪心配对，IoU ≥ 0.5 算命中，真值面积小于 32² 像素计作小目标。此项只检验取样帧行人匹配，未处理 MOT 忽略区，不能当作 COCO mAP。

|模式|标注|行人检测|命中|精确率|召回率|小目标命中|
|---|---:|---:|---:|---:|---:|---:|
|每帧|19,063|10,204|8,437|82.68%|44.26%|13 / 955|
|基线及优化 5 FPS|3,433|1,835|1,532|83.49%|44.63%|5 / 207|
|提前缩至 640，5 FPS|3,433|1,819|1,518|83.45%|44.22%|5 / 207|

相同六段的 954 帧中，优化版将 RGB 转换从 954 次降至 180 次。逐帧核对 180 个输出的序号、PTS、框数及全部 2,257 个框的类别与顺序，均一致。最大置信度差 0.00000381。MOT17-10 单框坐标分量最大差 0.69278 像素，按输出顺序配对的最小 IoU 为 0.99563，其他片段最大坐标差低于 0.0006 像素。详见 [逐段匹配](results/quality.csv) 和 [基线对齐](results/parity.csv)。

`yuv.py` 另用两个片段共 60 帧检查 3∶1 中心采样，以 PyAV 的 RGB 再采样为参照。满范围 BT.601 的实际 YUVJ420P 与重排得到的 NV12 平面直接生成 NCHW，两种布局结果一致，与 RGB 参考的最大差约 2/255，每帧相差超过一个灰度级的通道值占比中位数 3.31%。该 NumPy 原型只用于 [误差分析](results/yuv.csv)。补测将 04 片段的前 8 帧编码为四组带显式色彩标记的 H.264，使用 FFmpeg 重排得到带实际步长的 NV12 平面，在相同矩阵及范围下与 RGB 参照比较。全部 32 帧的平面与半平面输入输出一致。以下误差按有效图像区域通道分量统计，排除填充边界。受核分配与开发负载影响，这组只比较误差。生产默认路径继续使用 RGB。详见 [色彩回归](results/yuv-color.csv)。

|矩阵和范围|最大差值，按 8 位分量|逐帧平均绝对差的中位数|差值超过 1 的分量占比中位数|
|---|---:|---:|---:|
|BT.601 全范围|2|0.617|2.98%|
|BT.601 有限范围|3|1.017|19.71%|
|BT.709 全范围|2|0.594|3.79%|
|BT.709 有限范围|3|1.043|18.44%|

## 实时 RTSP 容量

基准通过 `LoadWithOptions` 设定共享预算。会话数为 max(4, 路数)，受控内存为 max(512, 192 × 路数) MiB，线程池最小工作线程数至少为 2 × 路数 + 推理许可 + 2。每路 1 个原生解码线程。SDK 可用 `YoloRuntime.LoadShared` 传入 `MemoryBudget`，普通 `Load` 默认最多 4 个会话。Web 同时最多 2 路直播。

推流端按 30 FPS 循环发送无 B 帧 H.264，TCP 回环。以下为整理数据时采用的短测筛选口径。每个点至少三轮，各轮每路输入均 ≥ 28.5 FPS，去首秒输出 ≥ 目标的 95%，含启动期的选中覆盖 ≥ 95%，发送到结果 P95 ≤ 750 ms，全部交付帧能匹配发送记录，结束时活动帧字节清零。这里的 750 ms 用于对比各路端到端时延。库中帧龄限制在推理前检查，另外还有网络、解码和推理耗时。各轮最差值见 [points.csv](results/points.csv)，实测通过的最大档位只给出短测下界。

### Windows 四个性能核

1080p，默认队列 1，固定 4 推理线程，单轮 8 秒，共三轮，按 03、04、11 轮换不同来源。全程总输出、全帧覆盖、选中覆盖均取各轮聚合后的中位数。末两列跨全部轮次和摄像头取极值。

|路数 × 每路目标|总输出 FPS|全帧覆盖|选中覆盖|去首秒最慢一路 FPS|最坏发送至结果 P95 ms|
|---|---:|---:|---:|---:|---:|
|1 × 25|23.924|80.7%|97.0%|24.81|80.7|
|1 × 30|28.696|96.6%|96.6%|29.94|84.3|
|2 × 10|19.318|32.6%|96.9%|9.80|111.1|
|4 × 5|19.547|16.6%|98.1%|4.97|557.0|
|8 × 2|15.917|6.7%|100%|1.98|811.0|
|16 × 1|15.812|3.3%|100%|0.57|3,150.3|

8 × 2 超过延迟阈值，16 × 1 的最差一路输入仅 14.75 FPS、选中覆盖 62.5%。低目标帧率仍要求解码全码流。按 4 × 5 的实测点，4 个性能核可承担每核 1 路这一档负载，不能按总输出除以较低目标帧率推导更多路数。

![多路 RTSP 总吞吐和最慢一路的 P95](results/video-capacity-zh.svg)

跨分辨率每路 5 FPS，1、2、4 路使用交替来源，6 路均使用 03。720p、1080p、1440p、2160p 的最高通过档分别为 6、4、6、4 路。6 路最坏 P95 依次为 416、1,364、352、680 ms。1080p 最低选中覆盖 74.3%，2160p 为 94.3%。片段和单轮时长不同，分别为 5 至 8 秒，无法推断尺寸与容量单调关系。另测单路 1080p 每秒 5、10、15 帧，去首秒最慢分别 4.94、9.68、14.79 FPS，后两组的最低选中覆盖 94.0%、94.7%，受启动丢帧影响。

同片段 03、目标 25 FPS 对照，基线实际发送 16.85、解码 14.97、输出 4.866 FPS，选中覆盖 39.0%，发送到结果 P95 1,956.9 ms。优化版分别为 29.94、29.69、23.926 FPS、97.0%、75.0 ms。对 04 片段，30 FPS 目标下队列 2 与 4 的全程输出 28.924 与 29.067 FPS，发送至结果 P95 83.8 与 90.9 ms。更深的队列减少了短时丢帧，同时增加了尾延迟。

### Windows 混合核与全核

使用 `final`、队列 4、每点 3 × 6 秒。0x3555 启用 6P+2E，0xfffff 启用所有 20 个逻辑处理器。推流进程固定在 16–19，全核组与其共享执行资源。这里显式设置推理并行度等于可用逻辑处理器数，保留此配置的实际退化。

|CPU / 并行度|1 × 30|4 × 5|8 × 5|三轮均通过的点|
|---|---:|---:|---:|---|
|6P+2E / 8|6.78|6.26|4.47|无|
|全核 / 20|17.78|19.87|35.74|4 × 5|

表内是总输出 FPS 中位数。8 线程单路第 2 轮推理阶段累计 5,478 ms 才交付 50 帧，队列淘汰 122 帧。全核 8 × 5 最慢一路去首秒 4.58 FPS，最坏 P95 1,039 ms。下面将推理并行度固定为 4 再比较两组 Windows 亲和性。

### AMD Linux 四个物理核

Ubuntu 26.04、.NET 11.0.1、Ryzen 7 8745H，处理器 0–3，推流器 4–5。同一 03 片段分辨率变体，通过 Annex B 无损重封装后推流，所有路独立连接。队列 4，每轮 5 秒，每点三轮，轮换档位顺序。共 52 个配置、156 轮。各单元格列出最高通过路数，括号内是首个未通过的实测路数。没有括号的格子，所测全部档位都通过，尚未测到上界。

|输入|5 FPS|10 FPS|15 FPS|25 FPS|30 FPS|
|---|---:|---:|---:|---:|---:|
|720p|8|4|3（4）|1（2）|1（2）|
|1080p|8|4|3（4）|1（2）|1（2）|
|1440p|6（8）|4|2（3）|1（2）|1（2）|
|2160p|4（6）|3（4）|2（3）|1（2）|1（2）|

1080p 的 8 × 5 全程总输出中位数 38.879 FPS，最差一路的全帧覆盖 16.1%、选中覆盖 96.0%，最坏发送到结果 P95 为 644.6 ms。2 × 30 总输出只有 42.018 FPS，最低选中覆盖 69.8%。2160p 的 6 × 5 最低选中覆盖 68.0%，最坏 P95 1,362.7 ms。这批测试只改变并发与目标速率，同一路径按路独立解码。各档实测路数分别为 5 FPS 的 4、6、8 路，10 与 15 FPS 的 2、3、4 路，以及 25 与 30 FPS 的 1、2 路。

### AMD 每路 5 FPS 的相邻档复测

将单轮延长至 30 秒，每个配置重复三轮。按上面的逐路阈值，从 720p 10 路、1080p 9 路、1440p 7 路、2160p 5 路出发，通过就增加一路，失败就减少一路。四组都找到了相邻的通过和失败档。此次共 24 轮、192 条逐路记录，所有输出都能关联发送时间，停止后持有帧数与字节数均为零。模型、二进制、四个物理核、队列 4 和 03 片段与前面的 AMD 短测一致。1440p 和 2160p 解码后仍输出 1080p RGB。

|源分辨率|通过 / 首败路数|通过档总输出 FPS|通过 / 首败最坏 P95 ms|通过档平均占用核数|通过档峰值 MiB|首败档最慢一路 FPS|首败档最低选中覆盖|首败档队列 / 过期丢弃|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|720p|10 / 11|49.76|629 / 997|3.74|571.71|4.61|91.33%|8 / 257|
|1080p|8 / 9|39.81|484 / 822|3.45|621.50|5.03|99.33%|0 / 0|
|1440p|7 / 8|34.85|619 / 1,060|3.61|646.45|4.51|88.67%|88 / 141|
|2160p|5 / 6|24.94|645 / 1,132|3.57|614.97|4.27|83.33%|157 / 151|

总输出和平均占用核数取三轮中位数，峰值取三轮最大值。最慢一路按去首秒速率计算，丢弃列为三轮合计。通过档每路输入均至少 29.96 FPS，最低全帧覆盖 16.57%、最低选中覆盖 99.33%，队列和过期丢弃均为零。30 FPS 源只选每六帧中的一帧，测试结束时仍有少量帧在途。

1080p 9 路总输出中位数达到 44.78 FPS，但最坏一路发送到结果 P95 为 822.35 ms，剔除前 5 秒后仍有 773.85 ms，超过本次 750 ms 的阈值。其余三个首败档还出现了过期丢弃，继续加路会牺牲已选帧的检测覆盖。相邻档位给出了这些固定输入、参数和 30 秒窗口下的实测边界，更长时间和不同场景下的多路容量仍需复核。

复测明细见 [逐档判定](results/sustained-points.csv)、[每轮资源和吞吐](results/sustained-runs.csv)、[逐路延迟及覆盖](results/sustained-cameras.csv) 和 [构建哈希](results/sustained-build.json)。Linux 复测使用先前的同名 Annex B 码流，推流进程固定在核 4、5，检测进程固定在核 0–3。以下命令假定构建输出位于 `artifacts/video/bench-jit`，`dotnet` 已在 PATH 中。

~~~bash
python3 benchmarks/VisionVideo/sustained.py --model "$model" --build bench-jit
python3 benchmarks/VisionVideo/sustained.py --export benchmarks/VisionVideo/results
~~~

### 1080p30 的 CPU 核数与路数

每路检测 5 FPS，回放 MOT17-03，队列 4 帧，单路解码 1 线程。每档三轮，每轮 6 秒。表内总输出取通过档三轮中位数，P95 取最慢一路。推理许可由所有流共享。

| CPU 亲和性 | 推理许可 | 通过 / 相邻失败路数 | 总输出 FPS | 通过 / 失败 P95，ms |
| --- | ---: | ---: | ---: | ---: |
| Intel 单个性能核 | 1 | 2 / 3 | 9.77 | 506 / 990 |
| Intel 6P + 2E | 4 | 1 / 2 | 4.98 | 352 / 986 |
| Intel 20 个逻辑线程 | 4 | 4 / 5 | 19.26 | 518 / 937 |
| AMD 单个物理核 | 1 | 2 / 3 | 9.93 | 516 / 1,029 |
| AMD 8 个物理核 | 8 | 14 / 15 | 68.37 | 728 / 925 |
| AMD 16 个逻辑线程 | 8 | 15 / 16 | 73.23 | 633 / 922 |

Windows 混合核在两路时最低选中覆盖率降至 80%。AMD 八个物理核跑 14 路时 P95 已接近 750 ms。全核组与本机推流器共享 CPU，AMD 八物理核组也与推流器共用两个物理核的 SMT 资源。短测包含启动开销，长期容量要按实际流复核。

推流器在 Windows 使用逻辑 CPU 16–19，在 AMD 使用 14、15。两端各 15 个配置，合计 90 轮、681 条逐路记录，17,940 个输出全部关联发送时间，停止时持有帧与字节均为零。先测每种核数的三个档位，再补 Windows 全核 5 至 10 路和 AMD 两种多核配置的 13 至 15 路。见[逐档判定](results/cpu-sweep-points.csv)和[逐路明细](results/cpu-sweep-cameras.csv)。

## 十分钟连续回放

每项单独跑一次 600 秒，短测三轮另存。Windows 4P 使用 04，Windows 4E 使用 03 和早期构建，推流器也在相同的效率核上。Linux 使用 03，先按队列 1、2、4 轮换各测三次 12 秒，队列 4 的选中覆盖最高。各平台、版本和场景单独解读。

|系统 / 目标 / 队列|已发送|解码|选中|输出|输出 FPS|全帧 / 选中覆盖|队列丢弃 / 停止边界|平均核数|峰值 MiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Windows 4E / 5 / 1|18,000|17,998|3,000|2,981|4.968|16.56% / 99.37%|19 / 0|1.215|350.38|
|Windows 4P / 25 / 1|18,000|17,998|14,998|14,390|23.982|79.95% / 95.95%|608 / 0|1.736|313.57|
|Windows 4P / 30 / 4|18,000|17,998|17,998|17,609|29.347|97.84% / 97.84%|389 / 0|2.065|420.99|
|Linux 4 核 / 30 / 4|18,001|17,999|17,999|17,993|29.986|99.97% / 99.97%|5 / 1|2.235|393.39|

|系统 / 目标|队列 P50 / P95 / P99 ms|处理 P50 / P95 / P99 ms|RGB 到结果 P50 / P95 / P99 ms|发送到结果 P50 / P95 / P99 ms|
|---|---|---|---|---|
|Windows 4E / 5|0.03 / 0.05 / 103.64|93.67 / 141.59 / 305.29|93.83 / 153.62 / 346.57|130.46 / 192.74 / 387.82|
|Windows 4P / 25|0.03 / 5.19 / 20.11|17.89 / 32.31 / 97.63|18.01 / 35.15 / 113.31|58.21 / 83.28 / 173.00|
|Windows 4P / 30|0.02 / 10.01 / 93.51|19.88 / 31.65 / 46.21|20.23 / 37.63 / 135.38|59.22 / 85.70 / 184.04|
|Linux 4 核 / 30|0.02 / 0.03 / 0.04|25.72 / 28.83 / 30.47|25.75 / 28.88 / 30.61|63.41 / 66.84 / 69.32|

Windows 25 FPS 组主动跳过 3,000 帧，剩余 608 次丢弃分布于 65 秒，其中 598 次之前的已交付帧耗时超过 40 ms，278 次附近存在超过 50 ms 的发送间隔，二者重叠。Linux 30 FPS 组首秒缺 5 帧，停止时差 1 帧，去首秒 29.998 FPS。Windows 30 FPS 组有 32 秒发生丢帧，最差一秒丢 26 帧，去首秒 29.356 FPS。389 次丢帧中，382 次前一帧处理耗时超过 33.33 ms，242 次附近有超过 50 ms 的发送间隔。其峰值持有 5 帧，进程累计分配 480.96 MiB，Gen 0 / 1 / 2 回收 9 / 6 / 5 次。四组结束时活动帧数和字节均为零，过期、重连丢弃及解码失败均为零。按源 PTS 将输出归入 600 个媒体秒，Windows 30 FPS 组中有 21 秒低于 25 帧，最低 4 帧。Linux 30 FPS 组最低 25 帧。按进程墙钟记录的最后两分钟平均工作集，Windows 分别为 420.10 与 420.12 MiB，Linux 分别为 188.49 与 188.49 MiB。各组的每秒 CPU、内存、掉帧位置和发送间隔见 `results/*-timeline.csv`、`*-memory.csv` 与 `*-missing.csv`。

![Linux 四物理核连续十分钟延迟分布](results/video-latency-zh.svg)

### 四核多路连续回放十分钟

两台机器各运行一次，Windows 固定 4 个性能核、4 路，Linux 固定 4 个物理核、8 路。每路独立回放相同的 1080p30 片段 MOT17-03，每秒选 5 帧，队列深度 4。每路最小速率去掉首秒，覆盖与延迟包含启动期。P95 和 P99 分别取各路最差值，丢弃按全程求和。

| 平台与路数 | 输出 / 选中 | 总 FPS | 最慢一路 FPS | 最低选中覆盖 | 发送到结果 P95 / P99，ms | 队列 / 过期 / 关闭 | 平均核数 / 峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Windows 4P × 4 | 12,000 / 12,000 | 19.998 | 5.000 | 100.00% | 114.5 / 127.5 | 0 / 0 / 0 | 1.47 / 450.0 |
| Linux 4C × 8 | 23,996 / 24,000 | 39.991 | 5.001 | 99.97% | 220.0 / 250.9 | 0 / 0 / 4 | 3.45 / 560.5 |

Windows 交付了全部选中帧。Linux 有 4 路在关闭时各少交付第 17,995 帧，合计选中覆盖 99.983%。最后两分钟的工作集中位数分别为 Windows 447.8 / 448.4 MiB、Linux 489.8 / 489.9 MiB。每个交付结果都与发送记录匹配，停止后持有帧数和字节数均为零。分钟表按结果交付时刻分组，每分钟取各路 P95 的最大值。

[全程汇总](results/multi-soak-runs.csv) · [各路核账](results/multi-soak-cameras.csv) · [分钟趋势](results/multi-soak-minutes.csv)

### 故障与释放

Windows 4P 对 04 做 3 × 9 秒故障注入。每 75 帧关闭连接，每 44 帧暂停 350 ms，发送随机抖动上限 12 ms，消费端每次延迟 110 ms，帧龄上限 150 ms，目标 10 FPS。三轮解码 246 / 243 / 243，选中 82 / 81 / 81，输出 47 / 47 / 46，队列淘汰 31 / 33 / 32，重连清理 3 / 1 / 3，过期及解码失败均为 0。三轮各重连 3 次，共 9 次均恢复输出。从收到 `Reconnecting` 事件到下一帧，三轮最慢分别 539、531、574 ms。全程输出中位数 5.18 FPS、选中覆盖 57.3%。停止时在途帧可能构成选中数与输出加丢弃之差。

Windows 与 Linux 的 .NET 11 JIT 各验证 9 组，NativeAOT 各验证 7 组，见 [逐项退出码](results/tests.csv)。验证范围包括原生库调用约定、文件读取、RTSP、媒体封装、旋转、VFR、无 PTS、30000/1001 采样、异常释放、取消与重连、单帧预算和几何映射。反射相关的借用视图及受管会话两组在 JIT 运行。Windows 的视频、FFmpeg 和 Yolo.Media 库另在 .NET 8、9、10、11 编译。

Linux 两核功能复核中，默认 NativeAOT 的 5 FPS 文件采样输出 30 帧，用时 298.77 秒，12 秒 RTSP 只交付 1 帧。使用 `-p:IlcInstructionSet=x86-64-v3` 后同一 RTSP 场景和 JIT 均交付 60 帧。这组有其他开发负载，只用于区分构建路径，目标机器必须支持对应指令集。图片和录像混合 HTTP 压力见[服务测试](../VisionCpu/README.md)。真实网络采集和跨路动态合批的收益仍待验证。

## 复测与原始记录

从仓库根目录运行。环境为 .NET 11 SDK、Python 3.12、FFmpeg 和 ffprobe，数据生成需要 libx264、libx265。Python 脚本按用途使用 psutil、NumPy、PyAV、OpenCV、Matplotlib、ONNX Runtime、OpenVINO、Ultralytics 和 Torch。`$model` 指向含 `yolov8n.onnx` 的运行时模型目录，SHA-256 为 `a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d`。`$weights` 指向同源的 `yolov8n.pt`。以下命令使用 Windows 机器的亲和性编号。

~~~powershell
dotnet build benchmarks/VisionVideo -c Release -p:NuGetAudit=false -o artifacts/video/current
python benchmarks/VisionVideo/prepare.py --cpus 12,13,14,15
python benchmarks/VisionVideo/run.py --model $model --mask 55 --scenes 03 --matrix 1x0,1x5 --rounds 3 --name sample-offline
python benchmarks/VisionVideo/run.py --model $model --mask 55 --scenes 03 --matrix 1x0 --modes rgb,tensor,detect --resolutions 720,1080,1440,2160 --rounds 3 --name sample-stages
python benchmarks/VisionVideo/reference.py --model $model --file artifacts/video/clips/MOT17-03-SDP-1080p.mp4 --output artifacts/video/ref4 --mask 55 --rounds 3 --frames 180 --engines ffmpeg,ffmpeg-rgb,ffmpeg-scale,opencv,pyav,pyav-rgb,pyav-ort,pyav-openvino,ultralytics --weights $weights
python benchmarks/VisionVideo/run.py --model $model --mask 55 --live --server-cpus 12,13,14,15 --matrix 1x25,1x30,2x10,4x5,8x2,16x1 --rounds 3 --seconds 8 --name sample-live
python benchmarks/VisionVideo/run.py --model $model --mask 55 --live --server-cpus 16,17,18,19 --matrix 1x30 --scenes 04 --queue 4 --seconds 600 --name sample-soak
python benchmarks/VisionVideo/run.py --model $model --mask 55 --live --server-cpus 12,13,14,15 --matrix 1x10 --scenes 04 --rounds 3 --seconds 9 --disconnect 75 --jitter-ms 12 --pause-every 44 --pause-ms 350 --consumer-ms 110 --age-ms 150 --name sample-faults
python benchmarks/VisionVideo/summarize.py artifacts/video/sample-live
python benchmarks/VisionVideo/capacity.py artifacts/video/sample-live
python benchmarks/VisionVideo/run.py --model $model --mask f000 --ordered --matrix 1x5 --boxes --name sample-labels
python benchmarks/VisionVideo/quality.py artifacts/video/sample-labels
python benchmarks/VisionVideo/yuv.py artifacts/video/clips/MOT17-04-SDP-1080p.mp4 artifacts/video/clips/MOT17-11-SDP-1080p.mp4 --output artifacts/video/yuv.csv
python benchmarks/VisionVideo/yuv.py artifacts/video/clips/MOT17-04-SDP-1080p.mp4 --color-check --frames 8 --output artifacts/video/yuv-color.csv
python benchmarks/VisionVideo/evidence.py sample-offline sample-stages sample-live sample-soak sample-faults sample-labels --output artifacts/video/report
~~~

`1x0` 代表单路全帧，`--matrix` 的目标采样率作用于 detect，rgb 与 tensor 始终逐帧。`--frames` 限制输出数。`--ordered` 按顺序表遍历原尺寸评估集。`--builds base,current` 用于比较两套构建，并在偶数轮反转顺序。可通过 `-p:VisionSourceRoot=...` 引用开放基准内部访问的冻结源码。Linux 回放可预先用 `-c:v copy -bsf:v h264_mp4toannexb,h264_metadata=aud=insert -f h264` 生成同名 .h264，再指定 `--annex-b`。命令行工具只用于生成测试数据、推流和外部对照。

核数复测在 Windows 使用 `final`、Linux 使用 `bench-jit`，在每个平台的独立输出根目录分别执行。Linux 复现使用 `artifacts/video` 作为示例根目录，实测目录为 `/tmp/vision-20261223/video`。将生成的 `sweep-*` 和 `soak-multi-*` 目录集中到 `artifacts/video` 后再导出。

~~~powershell
python -B benchmarks/VisionVideo/cpu_sweep.py --platform win --model $model
python -B benchmarks/VisionVideo/cpu_sweep.py --platform win --model $model --soak
python -B benchmarks/VisionVideo/cpu_sweep.py --platform amd --model $model --build bench-jit
python -B benchmarks/VisionVideo/cpu_sweep.py --platform amd --model $model --build bench-jit --soak
python -B benchmarks/VisionVideo/cpu_sweep.py --export benchmarks/VisionVideo/results
python -B benchmarks/VisionVideo/cpu_sweep.py --export benchmarks/VisionVideo/results --soak
~~~

原始输出位于 `artifacts/video/<批次>/<运行名>/`，含 `command.json`、`build.json`、`summary.json`、`frames-N.csv`、`memory.csv`，在线组另有 `sent.csv`，`--boxes` 启用 `boxes-N.csv`。重复执行使用新批次名。`evidence.py` 读取指定批次与 `ref4`、`yuv.csv`、清单和顺序表，发布 [逐路数据](results/cameras.csv)、[逐轮汇总](results/capacity.csv) 及稳态时间线。`quality.py artifacts/video/eval-baseline --compare artifacts/video/eval-sampled` 按相同片段名匹配单轮标注回归。`charts.py` 使用本目录 results 中的正式批次生成中英文图。

初始归档含 975 条逐路记录、274 轮带完整命令的 RTSP 回放和 90 个三轮短测配置。在线输出全部与发送端记录配对。带会话统计的记录结束时持有帧数与字节数均为零。另有 Linux 两核 JIT、通用 AOT、v3 AOT 的工程复核，单次数据保留于 `cameras.csv` 的 `evidence` 批次。
