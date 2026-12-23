# YOLOv8n、图片与视频 CPU 验收 · 2026-12-23

[收尾短测](FINAL.md)记录检测头写回优化、配对吞吐与逐字节复核。

[第二轮验收与复现](ROUND2.md)补充 AVX-512、默认 AOT、混合核调度、图片长批次、量化留出集和最终服务数据。下文保留首轮测量。

YOLOv8n 静态 640 × 640、FP32、batch 1。单会话连续处理 1,000 张不同 JPEG，Intel 四个性能核为 54.58 张/秒，AMD 四个物理核为 44.62 张/秒。相同像素入口和后处理下，分别达到 ONNX Runtime CPU 的 1.42 和 1.50 倍。完整 COCO val2017 AP 为 0.36708764。以下成绩来自本地源码构建。

- [执行器、图验证、每层耗时、JIT 汇编和预算消融](../Maomi.LLM.Yolo.KernelBenchmarks/README.md)
- [独立图片解码、缩放、颜色变换、JPEG 与像素误差](../Maomi.LLM.Image.Benchmarks/vision-2026-12-23.md)
- [视频、RTSP、故障注入、长期稳态和多路容量](../VisionVideo/README.md)
- [检测](results/detection.csv) · [相同张量](results/raw.csv) · [质量](results/quality.csv) · [框漂移](results/boxes.csv) · [服务](results/http.csv) · [逐层诊断](results/layers.csv)

## 构建与输入

主工作树 `G:/maomi-vision`，冻结副本 `G:/maomi-vision-base`，基于 `39cc476cb46ec4cb42ab52d17196e306f4136510`。冻结时带入原工作区的图片处理、TurboJPEG 和 DetectNchw 改动，`artifacts/baseline/files.json` 是测量前快照。基准需要访问内部阶段回调，给对照构建加入相同友元和测量工程。生产内核位于 YOLO 包，图像通用变换与解码、视频队列与 FFmpeg 分包。可选 ORT 后端只参与 JIT 对照。

| 环境 | Intel | AMD |
| --- | --- | --- |
| CPU | i5-13600KF，6P + 8E，20 逻辑线程，AVX2/FMA | Ryzen 7 8745H，8C/16T，AVX2/FMA、AVX-512 |
| 操作系统 / 可见内存 | Windows 11 10.0.26300 / 63.8 GiB | Ubuntu 26.04，Linux 7.0.0-22-generic / 28.7 GiB |
| 检测基准 | .NET 11.0.0 Release JIT | .NET 11.0.0 linux-x64 自包含 JIT |
| 1 / 4 / 8 核 | 0 / 0,2,4,6 / 0,2,4,6,8,10,12,13 | 0 / 0–3 / 0–7 |
| 全部逻辑线程 | 0–19 | 0–15 |

`DOTNET_TieredCompilation=0`，进程亲和性与 `DOTNET_PROCESSOR_COUNT` 同步。图片专项在 AMD 使用 .NET 10.0.3，视频专项的 Linux JIT 使用 11.0.1。独立测试报告列明每组实际环境。机器有其他开发服务，报告保留慢轮。闭环负载下的延迟反映指定并发度，原生内存只通过进程指标观测。逐层字节读写量来自图形状估算，未获取硬件 DRAM 或 LLC 计数。

[COCO val2017](https://cocodataset.org/#download) 的两个压缩包按官方 MD5 校验，图像和标注逐项关联。5,000 张、36,781 个实例，其中 48 张无实例、593 张仅 1 个、389 张至少 20 个，最多 63 个。`artifacts/coco/manifest.csv` 含每张来源、许可、SHA-256、原尺寸及标注 ID。随机种子 20261223，前 100 张用于调优，前 8 张也是预热输入。再取独立 1,000 张，三次按种子加轮次打乱。短测取对应顺序的前 100 或 500 张，每轮子集可能不同，同轮引擎使用相同输入。全量评分另用固定顺序。定向边界、复杂场景和视频标签的来源见专项清单。COCO 与官方 80 类顺序可直接对应。

| 文件 | SHA-256 |
| --- | --- |
| [yolov8n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) | `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` |
| 实测 yolov8n.onnx | `a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d` |
| 独立重新导出 | `d2f8f25ccc0bf048762cbd573b3453c23be4c0ad6e85b63e810b9fc50370a3a8` |

两次导出的 233 个节点和 144 个初始化器均相同。图模板只允许 63 组已学习卷积核和偏置的载荷变化。DFL、网格、形状、连接、算子属性等发生变化时使用原编译器。损坏模型、严格累加、关闭 SIMD、预算边界、取消和释放均有回归。原始模型的许可随其发行方，测试归档只保留来源和校验信息。

## 压缩 JPEG 到最终框

预读压缩字节、SkiaSharp 4.159.0 解码 RGB24、模型专用等比缩放及补边、推理、类别筛选、NMS、还原原图坐标。分数阈值 0.25，IoU 0.45，最多 300 框。每个组合启动独立进程，预热后计整批墙钟，包含工作分派。批外导出逐图计时和框，每项取三轮中位数。

| 1,000 图 × 3 | 三轮图/秒 | P50 / P95 / P99 ms | CPU ms/图 |
| --- | --- | --- | ---: |
| Intel C# | 54.58 / 52.92 / 54.64 | 18.25 / 19.66 / 20.73 | 64.22 |
| Intel ORT | 37.45 / 38.68 / 38.43 | 25.43 / 30.51 / 32.58 | 102.05 |
| AMD C# | 44.61 / 44.66 / 44.62 | 22.10 / 25.49 / 27.52 | 72.83 |
| AMD ORT | 29.87 / 29.73 / 29.79 | 33.45 / 35.40 / 37.96 | 134.20 |

表中为最终构建 win-release 和 amd-release。早期 1,000 图长批次 windows-1000 的 C# / ORT 中位数为 54.40 / 37.47，amd-final 为 43.29 / 28.78。最终构建对比同轮 ORT 的吞吐提升分别为 42.0% 和 49.8%。

Intel 100 图三轮的旧图为 5.08 张/秒，v4 为 54.11，最终算术版为 54.92。相应解码后的预处理、图执行和后处理从 1.770 / 190.269 / 0.834 ms 降至 0.223 / 15.335 / 0.169 ms。AMD 第一轮旧图 12.68、v2 为 38.01。最终 Intel 1,000 图组加载中位 129.61 ms、首张 75.67 ms，预热后 JPEG 解码 2.240、预处理 0.236、图执行 15.499、后处理 0.164 ms。分段中位数独立计算。主要开销仍为卷积，其次为 JPEG 解码。仅优化后处理的收益受这两个阶段限制。

固定四核增大并发。C# 共用 CPU 预算并允许借用空闲许可，ORT 每会话的 intra-op 为 max(1, 核数 / 工作数向下取整)。当工作数超过核数时，各引擎均受同一进程亲和性约束。SDK 基准显式把会话上限设为工作数，内存预算 2 GiB。生产默认每模型最多 4 个会话。

| 100 图 × 3，张/秒 | 1 会话 | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intel C# | 54.92 | 63.45 | 65.03 | 68.46 | 67.43 | 68.00 |
| Intel ORT | 38.36 | 36.29 | 48.99 | 48.58 | 48.70 | 48.49 |
| AMD C# | 43.29¹ | 48.28 | 56.19 | 52.70 | 52.62 | 52.93 |
| AMD ORT | 28.78¹ | 31.57 | 42.27 | 42.05 | 41.73 | 42.23 |

¹ AMD 单会话为与表内其他 AMD 档位同期的 amd-final 1,000 图长批次。Intel 8–32 会话来自后续 win-concurrency，使用一致的 100 张输入和阶段计时。工作数是已创建会话和并行循环上限，实际同时活跃的工作项由线程池和 CPU 配额决定。32 会话的受控峰值 645,188,195 B，4 会话为 104,131,427 B。超出四会话后共享同一组物理核，吞吐趋平，内存继续上升。单会话和多会话分别衡量延迟与吞吐。默认架构维持 batch 1 以保留取消、连接代次和单图输出边界。

### 编码输入复用

先给每个工作线程固定 16 MiB 做实验，AMD 单会话进程峰值从约 418 MiB 降至约 193 MiB。随后改为先检查图像上限，再通过 `SkiaImageDecoder.DecodeToWriter` 获取实际所需空间。YOLO 字节和内存入口只留存 4 块容量各至多 2 MiB 的空闲缓冲，独立会话在同步检测返回后归还，异常和取消同样归还。大于上限的缓冲区用完即脱离池。文件及流继续保留原入口的所有权约定。

AMD 四核三轮各 500 张，单会话逐图独立 RGB 与适配器分别 45.23 / 45.21 张/秒，每张托管分配 818,970 / 606 B，进程峰值中位数 418.3 / 193.2 MiB。四会话为 57.05 / 57.33 张/秒、822,132 / 26,151 B。三轮单会话和四会话共 3,000 组逐图检测框完全相同。池的收益来自分配和 GC 压力下降。适配器的 decode_ms 由总时间扣除三个内层回调估算，含入口与计时开销。

同样的 Windows 四性能核验证中，单会话从 54.16 到 54.94 张/秒，819,922 到 1,572 B/图，峰值工作集从 352.82 到 174.99 MiB。四会话为 67.50 / 68.41 张/秒、833,591 / 35,732 B/图，工作集从 471.84 到 243.61 MiB。两个会话数各 1,500 次逐图匹配。两端适配器在两个并发档位的三轮 Gen 2 回收次数中位数均为零。

## 相同输入到原始张量

Intel 四个性能核，轮换引擎顺序，每轮 100 图，每张输入均由同一预处理器导出。第一列以每轮 100 除以同步 Run 耗时之和，第二列用完整循环墙钟，包含 .NET 的输入拷贝。Python 的调用含各自入参及结果绑定。ORT 使用 CPU EP，OpenVINO 为单流、四线程、强制 f32。NCNN 通过 PNNX 转为 FP32，禁用 Vulkan 和 FP16。PyTorch 使用融合后的 Ultralytics CPU eval 模型。

| 实现 | Run 张/秒 | 整轮张/秒 | P50 / P95 / P99 ms |
| --- | ---: | ---: | --- |
| 原生 C# | 61.99 | 61.08 | 16.10 / 16.85 / 17.56 |
| OpenVINO 2026.5.1 | 43.68 | 43.66 | 20.98 / 32.24 / 36.28 |
| ORT .NET 1.23.2 | 43.13 | 42.68 | 22.66 / 27.46 / 29.62 |
| ORT Python 1.20.1 | 39.23 | 39.21 | 23.31 / 34.31 / 50.17 |
| NCNN 1.0.20261020 | 32.00 | 31.99 | 30.71 / 35.61 / 37.11 |
| PyTorch 2.6.0+cpu / Ultralytics 8.3.85 | 22.30 | 22.30 | 37.89 / 60.63 / 70.14 |
| OpenCV DNN 4.11.0 | 12.28 | 12.28 | 77.34 / 98.73 / 107.35 |

[首轮](results/raw-initial.csv) OpenVINO 中位 50.13 张/秒。最后一组 C# 三轮为 61.99、64.19、55.63。每轮前 5 张的原始输出以 .NET ORT 为参照，C# 最大坐标差 0.0039673，最大类别分数差 0.00001079，0.25 处未出现跨阈值或类别变化。其余引擎的差异逐轮保存在表内。这组测试的分位数使用 NumPy 线性插值。完整检测和 HTTP 使用最近秩。

## COCO 全量正确性

评分设置为 confidence 0.001、NMS IoU 0.70、MaxDetections 300。使用 pycocotools bbox，由模型索引映射到按 ID 升序的 80 个 COCO 类别，COCOeval 默认 maxDets 为 1/10/100。

| 版本 | AP | AP50 | AP75 | AP small / medium / large | AR small |
| --- | ---: | ---: | ---: | --- | ---: |
| 原图 | 0.36708711 | 0.51641241 | 0.39869307 | 0.177686 / 0.404927 / 0.518943 | 0.325764 |
| C# 专用图 | 0.36708764 | 0.51641232 | 0.39869227 | 0.177686 / 0.404930 / 0.518943 | 0.325764 |
| ORT | 0.36708739 | 0.51641236 | 0.39869224 | 0.177686 / 0.404929 / 0.518943 | 0.325764 |

IoU 0.50、得分 ≥ 0.25、排除 COCOeval 忽略项时，三组均为 TP 18,259、FP 7,303、FN 18,076，P 71.43%、R 50.25%。按同图、同类、IoU ≥ 0.5 从大到小一一配对，0.001 时总框数 689,837 → 689,838，3 张图框数变动，旧 43、新 44 个未配对，匹配框最大 xywh 分量差 38.2481 像素。这些低分预测存在排序、截断与 NMS 选择变化。将同一批结果再筛至 0.25 时 26,841 个框全部匹配，最小 IoU 0.9999578，最大 xywh 差 0.0024 像素，最大分数差 0.0000169。该比较保留 0.70 的 NMS 阈值。

另取 500 张各放大两倍、质量 95 重编码的 JPEG，498 张实际启用原生 IDCT 缩放。AMD 四核四会话，完整检测 55.50 → 57.10 张/秒，AP 0.393003 → 0.390961，小目标 AP 0.194719 → 0.194818，小目标 AR 0.326046 → 0.325564。默认关闭。衍生图按 2 倍比例回投坐标再评分。独立图片报告另含高分辨率、奇数尺寸和多种编码变体。

## 内核线程与实际核数

每轮 100 张，三轮中位数，单会话，表中单位为张/秒。推理线程上限和进程亲和性分别控制。四性能核对照取 windows-final，其他短测在最新适配器构建或相同算术的验证构建上运行。

| 环境 | 亲和性 | 推理线程上限 | C# | ORT |
| --- | --- | ---: | ---: | ---: |
| Windows | 1P | 1 | 17.58 | 12.75 |
| Windows | 4P | 4 | 54.92 | 38.36 |
| Windows | 6P+2E | 8 | 9.93 | 0.95 |
| Windows | 6P+2E | 4 | 9.71 | 4.18 |
| Windows | 全部 20 逻辑核 | 20 | 13.68 | 2.90 |
| Windows | 全部 20 逻辑核 | 4 | 12.19 | 15.78 |
| Linux | 1 物理核 | 1 | 16.18 | 12.12 |
| Linux | 4 物理核 | 4 | 45.30 | 30.30 |
| Linux | 8 物理核 | 8 | 57.27 | 21.46 |
| Linux | 8 物理核 | 4 | 47.15 | 29.90 |
| Linux | 16 逻辑核 | 16 | 58.56 | 28.63 |

在同一组 Windows 4P 上把单会话推理限制为 1、2、4 线程，C# 分别为 17.35、31.40、54.92 张/秒，ORT 分别为 12.91、23.15、38.36 张/秒。

Windows 6P+2E 的 8 线程 C# 每图约 163.12 CPU ms，按每秒 9.93 张折算仅用到约 1.62 个核。将预算改为 4，亲和性相同，吞吐仍低。全部逻辑核、4 线程时 ORT 超过 C#。本机给后台任务分配混合核时，两端框架均出现长尾，固定性能核收益最稳定。数据不足以区分异构调度、线程池和后台负载各自的比例。SDK 默认最多 4 个推理许可，库内不设置进程亲和性。AMD 从 8 物理核到 16 逻辑核只增加约 2.3% 吞吐，CPU 毫秒/图从 82.50 增到 127.86。

## Linux GStreamer

同一段 MOT17-03 的 1920 × 1080 H.264 MP4，AMD 逻辑 CPU 0–3，单路、一个解码线程、全量 180 帧。三轮按引擎轮转。GStreamer 1.28.2 使用 `qtdemux ! avdec_h264 max-threads=1`，RGB 组加入单线程 `videoconvert`，fakesink 关闭同步并逐帧记录 PTS 与字节数。Maomi 使用 FFmpeg 包、.NET 11.0.1 JIT 和 RGB 读取模式。表中从启动管线到读完并关闭，Maomi 原生库初始化和 GStreamer 初始化、构造管线均在计时外。GStreamer 的 Python 回调与 C# 帧交付成本不同。

| 阶段 | 三轮 FPS | 中位 CPU 秒/180 帧 |
| --- | --- | ---: |
| GStreamer 只解码 | 400.94 / 402.24 / 412.52 | 0.448 |
| GStreamer 到 RGB24 | 244.35 / 243.09 / 246.93 | 0.737 |
| Maomi 到 RGB24 | 267.38 / 280.43 / 282.46 | 0.657 |

每轮核对 180 帧及 RGB 字节数。GStreamer 逐帧 PTS 严格递增，Maomi 解码、转换与交付各 180 帧。[原始数据](results/gstreamer.csv) 含源视频 SHA-256。完整检测使用下节另行计时的端到端管线。

## 视频、队列与容量

Windows 四性能核，1080p 文件 180 帧逐帧检测从 5.05 提升到 54.99 FPS，包含执行器、图像和视频共同改动，三轮分别为 54.99 / 27.36 / 57.63。相同源文件 PyAV + ORT 28.84、PyAV + OpenVINO 35.65，均有 5,007 个框。OpenCV + Ultralytics 为 28.73，输出 4,719 个框，预处理存在差异。22 段留出录像全帧 2,796 次，5 FPS 采样 660 次。解码保留帧间依赖，在 PTS 选中后才转换为 RGB。离线背压阻塞，直播淘汰最旧排队帧，帧内存受队列深度和字节双重约束。

| 回环 RTSP 1080p30，600 秒 | Windows 4P，04 | Linux 4C，03 |
| --- | ---: | ---: |
| 输出 / 解码 | 17,609 / 17,998 | 17,993 / 17,999 |
| 有效 FPS / 全帧覆盖 | 29.347 / 97.84% | 29.986 / 99.97% |
| 发送到交付 P50 / P95 / P99，ms | 59.22 / 85.70 / 184.04 | 63.41 / 66.84 / 69.32 |
| 队列淘汰 / 关闭边界 | 389 / 0 | 5 / 1 |
| 平均占用核数 / 峰值 MiB | 2.065 / 420.99 | 2.235 / 393.39 |
| 最后两分钟逐分钟工作集 MiB | 420.10 / 420.12 | 188.49 / 188.49 |

每端各一次连续回放，队列 4，帧龄上限 750 ms，进程结束时持有帧与字节均为 0。Windows 21 个媒体秒输出低于 25 帧，最低 4 帧。382 次丢帧前的处理超过 33.33 ms，242 次附近有超过 50 ms 的发送间隔，两组有重叠。Linux 最低每秒 25 帧。Windows 队列 1、目标 25 的独立长测只有 23.98 FPS。现场还要计入采集、编码和摄像头到服务器的网络时延。

[每档最差一路和三轮判据](../VisionVideo/results/points.csv)覆盖 90 个短测配置。每路 5 FPS 时，720p / 1080p / 1440p / 2160p 的 Windows 4P 最高通过 6 / 4 / 6 / 4 路，AMD 4C 最高通过 8 / 8 / 6 / 4 路。AMD 1080p 的 2 × 30 仅得 42.018 FPS，最低选中覆盖 69.8%。Windows 8 × 2 的 P95 达 811 ms，16 × 1 最低输入仅 14.75 FPS。每一路仍有解码成本，按单路推理帧率线性放大会高估容量。Windows 6P+2E 及全核下按逻辑核数开推理线程时，单路 30 的实测只有 6.78 和 17.78 FPS。故障注入共 9 次重连恢复，最慢恢复 574 ms。详见[阶段重叠、逐帧匹配、色彩误差、回放命令与容量明细](../VisionVideo/README.md)。

AMD 将每路 5 FPS 的单轮时长增至 30 秒后，相邻档测试各重复三轮。720p、1080p、1440p、2160p 的通过 / 首败路数依次为 10 / 11、8 / 9、7 / 8、5 / 6。通过档最低选中覆盖 99.33%，最坏一路发送到结果 P95 依次为 629、484、619、645 ms。1080p 9 路选中覆盖仍达 99.33%，但 P95 达 822 ms。高分辨率输入在解码后最大输出 1080p RGB。见[三轮延长测试](../VisionVideo/results/sustained-points.csv)。

补测同段 1080p30、每路 5 FPS，共 90 轮，每档 3 × 6 秒。两端单核均通过 2 路，3 路失败。Windows 6P+2E 与 20 个逻辑线程均限制为 4 个推理许可，通过 / 相邻失败分别为 1 / 2 路和 4 / 5 路。AMD 8 个物理核与 16 个逻辑线程均使用 8 个许可，结果为 14 / 15 路和 15 / 16 路。推流器与全核组共享 CPU，AMD 八物理核也与推流端共享 SMT 资源。[各档最慢一路](../VisionVideo/results/cpu-sweep-points.csv)包含启动损失与过期丢帧。

### 四核多路连续回放十分钟

两台机器各运行一次，Windows 固定 4 个性能核、4 路，Linux 固定 4 个物理核、8 路。每路独立回放相同的 1080p30 片段 MOT17-03，每秒选 5 帧，队列深度 4。每路最小速率去掉首秒，覆盖与延迟包含启动期。P95 和 P99 分别取各路最差值，丢弃按全程求和。

| 平台与路数 | 输出 / 选中 | 总 FPS | 最慢一路 FPS | 最低选中覆盖 | 发送到结果 P95 / P99，ms | 队列 / 过期 / 关闭 | 平均核数 / 峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Windows 4P × 4 | 12,000 / 12,000 | 19.998 | 5.000 | 100.00% | 114.5 / 127.5 | 0 / 0 / 0 | 1.47 / 450.0 |
| Linux 4C × 8 | 23,996 / 24,000 | 39.991 | 5.001 | 99.97% | 220.0 / 250.9 | 0 / 0 / 4 | 3.45 / 560.5 |

Windows 交付了全部选中帧。Linux 有 4 路在关闭时各少交付第 17,995 帧，合计选中覆盖 99.983%。最后两分钟的工作集中位数分别为 Windows 447.8 / 448.4 MiB、Linux 489.8 / 489.9 MiB。每个交付结果都与发送记录匹配，停止后持有帧数和字节数均为零。分钟表按结果交付时刻分组，每分钟取各路 P95 的最大值。

[全程汇总](../VisionVideo/results/multi-soak-runs.csv) · [各路核账](../VisionVideo/results/multi-soak-cameras.csv) · [分钟趋势](../VisionVideo/results/multi-soak-minutes.csv)

### 直接从 YUV 生成张量的检测回归

用 [yuv_detection.py](yuv_detection.py) 将同一完整 1080p 帧分别从 PyAV RGB24 和原生 YUV420 平面生成带 140 行上下补边的 NCHW，按 3∶1 中心位置取样。交错 UV 重排版的张量与直接读平面逐元素相同。两条候选输入依次交给同一个 .NET 11 C# `DetectNchw` 会话，使用 0.25 / 0.45，按同帧行人 IoU ≥ 0.5 一对一匹配。

| 片段 | 帧 | 标签 | RGB 行人 / 命中 | 直转行人 / 命中 |
| --- | ---: | ---: | ---: | ---: |
| MOT17-04 | 180 | 7,370 | 3,847 / 3,375 | 3,841 / 3,376 |
| MOT17-11 | 180 | 2,335 | 1,400 / 1,147 | 1,395 / 1,143 |

[360 帧结果](results/yuv-detection.csv)中，命中从 4,522 降至 4,519。两段均无面积小于 32² 的有效行人标注。通道偏差见视频专项，有限范围最大 3/255。这个原型仅覆盖指定几何和色彩范围。生产使用 RGB 路径，提前缩放同样只适合单独验证过质量的场景。

## 多用户 HTTP

`http_load.py` 按轮次交替启动 Kestrel，服务固定四核，客户端绑定另外两个核心，保持 HTTP/1.1 连接。8 张独立预热，之后每档 100 张不同图片，三轮 1、2、4、8、16、32 并发。延迟由客户端发送到读完整个响应，包含网络栈、Base64、等候、推理与序列化。成功吞吐为 200 数除以全部图片请求的墙钟，包括拒绝。分位数按成功请求计算。服务就绪、首请求、每档结束时 RSS 和服务 CPU 见[逐轮表](results/http.csv)。

| 环境 | 并发 | 每模型会话 | 成功图/秒 | P50 / P95 / P99，ms |
| --- | ---: | ---: | ---: | --- |
| Windows | 8 | 1 | 54.38 | 146.36 / 150.54 / 162.34 |
| Windows | 8 | 2 | 63.11 | 125.61 / 136.40 / 138.33 |
| Windows | 8 | 4 | 67.32 | 117.46 / 174.60 / 179.11 |
| Windows | 32 | 4 | 66.98 | 287.30 / 1,110.53 / 1,112.28 |
| Linux | 8 | 1 | 43.87 | 175.70 / 217.31 / 229.06 |
| Linux | 8 | 2 | 53.46 | 146.45 / 168.05 / 175.31 |
| Linux | 8 | 4 | 55.72 | 140.75 / 207.53 / 225.66 |
| Linux | 32 | 4 | 56.94 | 552.53 / 774.34 / 1,039.95 |

旧版在 Windows、Linux 的 1,800 次请求中各有 1,485、1,484 次 429。单并发下分别为 4.56、11.26 张/秒。旧版遇到占用立即返回，较高并发的延迟仅代表少量成功请求。新版两端各 5,400 次全部成功。8 并发的两端结果都显示，2 会话的 P95 较低，4 会话的吞吐较高。Windows 的 4 会话在 32 并发下 P95 超过 1 秒。AMD 的 48 / 64 并发过载共 1,440 次，292 成功、1,148 次 429，三轮均通过恢复探测。

- 认证后、JSON 绑定前最多 36 项、96 MiB，单体上限 6 MiB，未知长度按上限预留。解码前每张图片最大 4 MiB，等待许可最多 32 项、64 MiB UTF-16 数据、3 秒。`MAOMI_YOLO_MODEL_CONCURRENCY` 为 1–4，默认 1。全局同时至多 4 个任务，受控模型内存 512 MiB。进程实际 RSS 另含托管堆、上传、原生解码和其他运行成本。
- 图片缓存空闲会话，视频获取许可后清理空闲工作区。图片、视频模型共享 CPU 预算，上限为 4 与可用 CPU 两者中的较小值。FFmpeg 原生解码线程另行限定。视频沿用入场失败立即返回的语义。生产 Web 同时最多两路直播。
- 两端各 1,200 张图片和 12 个 84 帧 MP4 的混合请求全部完成。四会话、16 图片并发，Windows 49.29 图/秒、P95 404.18 ms、视频 2.80 秒，Linux 41.90 图/秒、P95 477.50 ms、视频 3.32 秒。图片计时由启动视频前至收齐图片，含 50 ms 起始间隔，`total_seconds` 还等待视频终态。
- 再用 Windows 四会话同时上传 MOT17-05、06 两段不同的 84 帧录像。4 / 16 图片并发时成功吞吐 33.16 / 32.86 张/秒，图片 P95 为 179.56 / 564.44 ms，各轮等到最后一个视频完成的整批耗时中位数 4.21 / 4.02 秒。三个轮次合计 600 张图片、12 段录像。
- Windows 两个独立目录加载相同权重，每模型 2 个会话，4 / 16 并发分别为 65.04 / 66.43 图/秒，600 张全部完成。该实验检查多模型目录和资源共享，权重相同。不同网络的公平性仍需另测。
- [自动核对](results/verification.json)逐一比较最新服务 14,708 个成功图像响应和对应 SDK 框，包括双目录、过载及两端 AOT，类别、坐标、分数和顺序均一致。38 段录像均有 84 个输出与一条 complete，解码错误、最终持有帧和字节均为零。

## 构建标识与工程复测

[构建和脚本 SHA-256](results/builds.json)按目录标识不同轮次。`win/base` 位于冻结树的 `benchmarks/VisionCpu/bin/Release/net11.0`。`win` 和 `linux` 中的 v2、v4 是早期卷积方案，final 包含分段累加等算术改动，accept 增加紧预算检查，verified 同步图片库修订。adapter 合入损坏图回退和写入区复用，web0 为对照服务，web1、web2 为迭代版本，web3 为最终服务。本地包和最终 Windows/Linux 图片检测基准运行目录中的 YOLO DLL SHA-256 为 `625f6f67ccfc87e46a4b4e625e7fb6c99eee2c49a8db1c6036f2065c29f8c8b3`。视频有独立的构建记录，Windows final 使用同一 YOLO DLL，Linux 视频的 bench-jit 使用 [0733bfa2 构建](../VisionVideo/results/sustained-build.json)。最终方案重新执行全量验证和性能对照，历史轮次也在 CSV 中保留。两端最终版本每轮 1,000 张、共 6,000 次 C# 检测逐框匹配前一轮对应结果。

| 检查 | 结果 | 本地记录 |
| --- | --- | --- |
| 图片 | Windows 默认、禁 AVX2、禁硬件内在函数各 36 项，独立包跨框架和 AOT 通过 | `artifacts/image/image-cpu-2026-12-23.zip` |
| 原生 YOLO | Windows 与 Linux 独立 .NET 8–11 JIT、.NET 11 通用与 v3 AOT 共 12 组通过 | `artifacts/kernel/compat` |
| 适配器 / 可选 ORT | 框架编译、12 组 YOLO 测试、独立 ORT JIT 消费及退出释放通过 | `artifacts/adapter-build-1.log`、`artifacts/check-ort2/evidence.json` |
| 原生 FFmpeg | 两平台文件、哈希、ABI 与锁定导出表校验通过。Linux 导出清单按锁定文件的 CRLF 签名检出 | `artifacts/recheck-0.log`、`artifacts/recheck-1b.log` |
| Video / Yolo.Media | 两平台每端 JIT 9 组、AOT 7 组，另用本地 NuGet 源在两端 JIT 和 AOT 处理夹具 | [逐组结果](../VisionVideo/results/tests.csv)、`artifacts/check-media2/evidence.json`、`artifacts/media-linux2.log` |
| Web | 上传清理、准入、SSE、停止、终态保留、负载恢复通过。两平台 v3 AOT 各 8 张图片和 84 帧 MP4 | `artifacts/web-*.log`、`artifacts/http-web-aot3`、`artifacts/http-linux-aot` |
| CLI | Windows JIT 与 AOT 各 57/57，Linux JIT 与 AOT 各 55/55，两个设备路径检查只在 Windows 执行 | `artifacts/integration-1.log`、`artifacts/integrated-4.log`、`artifacts/cli-linux.log` |
| 文档示例 | 5 个 C# 示例独立引用本地 0.1.5 包运行。输入 640 × 445，画面偏移 (0,97)，识别 5 个目标，录像输出至序号 84。共享预算示例同时处理 8 个不同录像，每段 30 次输出，释放后 sessions=0、bytes=0 | `artifacts/sample-*.log` |

默认 .NET 11 Native AOT 的独立消费程序在两端均报告 AVX2/FMA 不可用，走通用图。Linux 两核的默认 AOT 组检测 30 帧耗时 298.77 秒。指定 `-p:IlcInstructionSet=x86-64-v3` 后，在支持该指令集的两端进入专用图。要对部署目标的实际 ISA、二进制及负载复测。

## 复现

在仓库根目录运行，使用 .NET 11 SDK、PowerShell 7 与 Python 3.12。图像、内核和视频环境见各专项。Python 工具使用 requests、psutil、NumPy、Pillow、pycocotools、pandas、Matplotlib、ONNX 和所测引擎。`artifacts/yolov8n` 放置同一份 ONNX、labels.txt、meta.json，核对上文哈希。各示例使用新输出目录，避免后一次运行覆盖已归档的测量。

~~~powershell
$bench = 'benchmarks/VisionCpu'
$run = 'artifacts/repro/bin/Maomi.LLM.VisionCpu.dll'
$base = 'G:/maomi-vision-base/benchmarks/VisionCpu/bin/Release/net11.0/Maomi.LLM.VisionCpu.dll'
dotnet build $bench -c Release -o artifacts/repro/bin
python "$bench/coco.py"
python "$bench/matrix.py" $base $run artifacts/repro/c4 --cpu 0,2,4,6 --count 1000 --variants managed,ort
python "$bench/matrix.py" $base $run artifacts/repro/workers --cpu 0,2,4,6 --count 100 --workers 1,2,4,8,16,32 --variants managed,ort
python "$bench/matrix.py" $base $run artifacts/repro/old --cpu 0,2,4,6 --count 100 --variants base,managed,ort
python "$bench/matrix.py" $base $run artifacts/repro/reuse --cpu 0,2,4,6 --count 500 --workers 1,4 --variants managed,adapter
python "$bench/matrix.py" $base $run artifacts/repro/full --cpu 0,2,4,6 --list all --count 5000 --confidence 0.001 --iou 0.70 --workers 4 --rounds 1 --variants adapter
python "$bench/evaluate.py" artifacts/repro/full/adapter-c4-w4-r0
python "$bench/compare_boxes.py" artifacts/baseline/full artifacts/repro/full/adapter-c4-w4-r0 artifacts/repro/diff
python "$bench/large_jpeg.py"
foreach ($decoder in 'turbo','scaled') {
    python "$bench/matrix.py" $base $run "artifacts/repro/$decoder" --dataset artifacts/large-jpeg --fixed-order --cpu 0,2,4,6 --workers 4 --count 500 --variants managed --decoder $decoder --confidence 0.001 --iou 0.70
    python "$bench/evaluate.py" "artifacts/repro/$decoder/managed-c4-w4-r0" --scale 2
}
~~~

用 `--threads 4` 可在较大的亲和性集合内限制推理线程数。Linux 选择相应的 CPU 编号，`dotnet publish -r linux-x64 --self-contained true` 后可将可执行文件直接传给 matrix.py。仅复测最新后端时，首个参数也可以传入 `$run`，并用 `--variants managed,ort`。冻结版基准工程位于冻结树，沿用当时的 API。

~~~powershell
$pt = 'artifacts/yolov8n.pt'
$independent = 'artifacts/independent-export/yolov8n.onnx'
dotnet $run artifacts/yolov8n artifacts/coco warm0.txt artifacts/tensors export 4 1 8
foreach ($round in 0,1,2) {
    dotnet $run artifacts/yolov8n artifacts/coco "test$round.txt" artifacts/tensors export 4 1 100
}
pnnx artifacts/yolov8n/yolov8n.onnx 'inputshape=[1,3,640,640]' fp16=0
python "$bench/reference_matrix.py" $run $pt $independent --root artifacts/repro/reference
python -B "$bench/yuv_detection.py" $run --output artifacts/repro/planes
~~~

`$pt` 为上文的指定 checkpoint，`$independent` 为用相同导出参数重新生成的 ONNX。可用仓库的 `tools/model-export/export_yolo_onnx.py --input` 导出，按脚本实际输出目录设置路径。逐元素对照由 `verify_reference.py` 统一核对图、权重、图像顺序与每轮 5 张样本的原始张量。

~~~powershell
dotnet publish src/Maomi.LLM.Web -c Release -r win-x64 -o artifacts/repro/web
$app = 'artifacts/repro/web/Maomi.LLM.Web.exe'
$old = 'artifacts/win/web0/Maomi.LLM.Web.exe'
python "$bench/http_load.py" $old $app artifacts/repro/http --cpu 0,2,4,6 --client 14,16
python "$bench/http_load.py" $old $app artifacts/repro/mixed --cpu 0,2,4,6 --client 14,16 --slots 2,4 --concurrency 4,16 --video artifacts/video/clips/MOT17-06-SDP.mp4
python "$bench/http_load.py" $old $app artifacts/repro/pair --cpu 0,2,4,6 --client 14,16 --slots 4 --concurrency 4,16 --video artifacts/video/clips/MOT17-06-SDP.mp4 artifacts/video/clips/MOT17-05-SDP.mp4
python "$bench/http_load.py" $old $app artifacts/repro/burst --cpu 0,2,4,6 --client 14,16 --slots 4 --concurrency 48,64 --count 240
pwsh -File tools/video/verify-ffmpeg-vendor.ps1
pwsh -File tools/video/verify-ffmpeg-vendor-linux.ps1
pwsh -File tools/video/test-yolo-video-package.ps1 -ModelDirectory artifacts/yolov8n
pwsh -File tools/test-yolo-onnxruntime-package.ps1
~~~

Linux GStreamer 需要系统 Python 的 gi、Gst 1.0、qtdemux、avdec_h264 和 videoconvert。先按视频报告构建 VisionVideo，再指定对应路径。

~~~bash
python3 benchmarks/VisionCpu/gstreamer.py "$DOTNET_ROOT/dotnet" artifacts/video/current/Maomi.LLM.VisionVideo.dll artifacts/yolov8n artifacts/video/clips/MOT17-03-SDP-1080p.mp4 artifacts/repro/gst
~~~

原始数据按批次存放在 `artifacts`。检测目录有 `summary.json`、`samples.csv`、`boxes.jsonl`，评分另含 `accuracy.json` 和逐图 `iou50.csv`，框差异在 `diff-*/differences.csv`。HTTP 每个 `s会话数-r轮次` 目录保存启动记录、逐档 CSV、状态码及完整响应，混合视频另存事件。图表按本次归档的目录名读取，重建时运行 `python benchmarks/VisionCpu/summarize.py`、`python benchmarks/VisionCpu/verify_results.py`、`python benchmarks/VisionCpu/build_manifest.py G:/maomi-vision-base` 和 `python benchmarks/VisionCpu/charts.py F:/workspace/maomi-docs/docs`。

## 归档与剩余瓶颈

本机原始数据包为 `G:/maomi-vision/artifacts/vision-cpu-evidence-20261223.zip`，旁边的 `.sha256` 文件给出整包摘要。运行 `python -B benchmarks/VisionCpu/archive_results.py` 可在当前目录结构下重新收集并逐项检查 ZIP 的 CRC。归档包含基线清单、构建标识、各轮 JSON 和 CSV、原始检测框及抽样张量输出、逐帧记录、推流记录、内核反汇编、独立图片数据包、复现脚本和验证日志。模型、原始媒体及生成的输入张量按各专项的清单与准备脚本单独取得。归档内保留早期失败和后续修复的工程日志，复测入口及最终状态见上表。

- 模型仍由卷积主导。单线程诊断中卷积占各层中位数之和的 95.7%，优先复测 80×80 分类分支的块大小和权重复用。现有专用图要求静态结构、布局、常量和 CPU 指令集同时匹配。低内存和通用 AOT 的回退成本要单独计入容量。
- 通用 RGB 224×224 部分融合路径变慢，超大图和异常长宽比仍有独立像素分配。原生 JPEG 缩放和 YUV 直转均实测到质量变化。应增加有真实小目标标注的原生高分辨率图和不同色彩范围录像再评估。
- Windows 混合核有明显的调度长尾。下一轮按每次工作线程唤醒、迁核和卷积同步等待定位。Linux 还需在隔离推流端、不同码率与运动强度下重复相邻档测试。现有回环测试只能测量本机发送到交付的延迟。
- 当前模型固定 batch 1。跨路合批需要新的图契约，还要同时约束等待时间、取消和重连代次。本轮保留每路独立队列及共享推理许可。服务间对不同模型的公平性需要异构权重和独立的请求序列。
