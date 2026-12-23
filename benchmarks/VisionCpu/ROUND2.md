# YOLOv8n、图片与 RTSP 第二轮验收

2026 年 12 月 23 日，本地工作树 `G:/maomi-vision`，分支 `codex/vision-cpu-20261223`。本轮沿用[首轮的硬件、模型和数据划分](README.md)，冻结 207 个源文件与脚本，逐个核验 SHA-256。两轮都基于 `39cc476cb46ec4cb42ab52d17196e306f4136510`，有本地未提交修改。[本轮源码及构建清单](round2-results/builds.json)与首轮的 [builds.json](results/builds.json) 分开保存。

| 同口径复测 | 第一轮 | 第二轮 | 第二轮对照 |
| --- | ---: | ---: | ---: |
| Intel 4P，单会话 JPEG 至框，张/秒 | 54.58 | 54.35 | ORT 38.95，1.40 倍 |
| AMD 四核，单会话 JPEG 至框，张/秒 | 44.62 | 47.41 | ORT 29.72，1.60 倍 |
| Intel 4P，纯 Run，张/秒 | 61.99 | 64.05 | 首轮 OpenVINO 43.68、ORT .NET 43.13 |
| Intel 4P，4 会话 8 并发 HTTP，成功图/秒 | 67.32 | 66.60 | 本轮 P95 172.05 ms |
| AMD 四核，4 会话 8 并发 HTTP，成功图/秒 | 55.72 | 59.09 | 本轮 P95 195.68 ms |
| Windows 04，1080p30，600 秒 | 29.347 FPS | 29.987 FPS | 解码帧覆盖率 97.84% → 99.97% |

本轮 Windows 最终性能组启用进程级 High QoS，首轮使用系统策略。长时间结果包含内核、视频采样、调度及环境变化。用于隔离调度影响的同版本配对试验见下文。Intel 四核完整检测比首轮低 0.4%，AMD 提高约 6.3%。本轮两端均超过同轮 ORT 20% 的目标。Intel 纯计算 75 张/秒、完整检测 65 张/秒、HTTP 80 张/秒三个挑战值分别还差 10.95、10.65、12.73 张/秒，以各业务的最佳三轮中位数计。

## 复测范围

- Intel Core i5-13600KF，Windows 11 10.0.26300，6P+8E、20 逻辑线程，63.8 GiB，SDK 11.0.100，.NET 11.0.0。四个性能核为 0、2、4、6，混合核加 8、10、12、13。AMD Ryzen 7 8745H，Ubuntu 26.04，8C/16T，28.7 GiB，SDK 11.0.101。检测为 .NET 11.0.0 自包含宿主，视频与 Web 为 11.0.1。AMD 检测进程使用 CPU 0–3。两机性能任务各自串行，长测期间在其他核心执行过工程验证与精度计算，主机存在共享缓存、服务和系统调度干扰。
- YOLOv8n 静态 640×640，FP32，batch 1，ONNX SHA-256 为 `a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d`。SkiaSharp 4.159.0 解码，ORT CPU 1.20.1 单会话四线程。两端检测共用 C# 模型程序集 `3f4fa17bd098eb072fe5c572a8032b24e97cdb8dc71a38a94d4e92ce697db0d2`。Linux 原地编译 Web 和视频模型程序集为 `fa3b95eb1060b5637f934db0bbf03c56b6b1658c1244730cb2d9d0d621780a77`。各进程的入口、参数和输入散列见 `run.json`、`command.json`、`build.json`。
- [逐轮检测记录](round2-results/detection.csv)按预热后整批墙钟计，内存中的 JPEG 经过 RGB24、缩放补边、归一化、推理、NMS 和坐标映射。阈值 0.25，IoU 0.45，最多 300 框。三轮各 1,000 张不同 COCO 图片，轮换引擎顺序。同轮统一顺序，调优 100 张与三份正式清单的交集为零。批外写出逐图计时、检测框和张量。表中时间为各轮分位数的中位数。
- Intel 纯 Run 三轮各 100 个相同输入，计算为样本数除以 `samples.csv` 中 `infer_ms` 之和，得到 64.05、60.69、65.63 张/秒。加入每图 4,915,200 字节输入复制后的整批中位数为 63.07 张/秒。15 份导出原始输出与首轮 C# 字节一致，和 ORT 的坐标最大绝对差为 0.0039673，分类最大差 0.00001079，最高分类分数跨 0.25 的次数为零。[首轮同张量七引擎逐轮数据](results/raw.csv)还包括 ORT Python、PyTorch、NCNN、OpenCV DNN。第二轮新增同场对照为 JPEG 全链路的 ORT CPU。

| JPEG 到框 | 三轮吞吐，图/秒 | P50 / P95 / P99，ms | CPU ms/图 | 加载 / 首图，ms |
| --- | --- | --- | ---: | --- |
| Intel C# | 53.39 / 54.40 / 54.35 | 18.33 / 19.67 / 21.05 | 64.06 | 128.81 / 78.17 |
| Intel ORT | 38.95 / 38.96 / 38.59 | 25.29 / 30.01 / 31.16 | 101.61 | 169.60 / 70.99 |
| AMD C# | 47.41 / 47.09 / 47.90 | 20.84 / 23.86 / 25.88 | 68.21 | 137.45 / 83.84 |
| AMD ORT | 29.73 / 29.72 / 29.63 | 33.52 / 35.64 / 38.08 | 134.48 | 137.74 / 87.52 |

Intel 解码、预处理、图执行、后处理各自中位数为 2.224、0.222、15.579、0.169 ms，AMD 为 3.097、0.245、17.106、0.284 ms。两端最大的时间开销依然是模型执行。Intel 想达到完整 65 张/秒，整批平均每张可用 15.38 ms，已经低于本轮单独的图执行中位数。仅消除 JPEG 或 NMS 无法稳定达到这个目标。

## 内核、调度及内存

[交替配对](round2-results/ab.csv)每组按 AB、BA、AB 跑三轮，每轮核对逐图框值及顺序。模型特化代码位于 YOLO 包。每会话独占工作区，同一模型共享只读权重。通用 Runtime 负责调度与预算。

| 变化 | 1 会话，图/秒 | 4 会话，图/秒 | 每轮图片 |
| --- | ---: | ---: | ---: |
| AMD 4C，AVX2 → AVX-512，6 像素 × 16 通道 | 44.04 → 46.40 | 58.08 → 58.98 | 200 |
| AMD 4C，AVX-512 直卷 6 → 10 像素 | 46.48 → 47.58 | 58.94 → 60.92 | 200 |
| Windows 6P+2E，4 许可，同一最终版开关 QoS | 9.46 → 54.65 | — | 100 |
| Windows 6P+2E，8 许可，调度专项版 | 8.40 → 70.99 | — | 50 |
| Windows 全部 20 逻辑线程，4 许可，调度专项版 | 16.32 → 53.22 | 21.84 → 65.25 | 100 |

AMD 直卷每次复用一块 16 通道权重，覆盖十个像素，Winograd 保留六个位置，沿用相同的 FMA 顺序。Linux JIT 的 `linux/direct.asm` 可见十条带广播的 ZMM 乘加。仅自动派发且启用 FP32 FMA 时使用 AVX-512，显式 AVX2 受限。图、常量、形状或计算策略不匹配时保留通用路径。第一组四会话 P95 从 73.86 升到 77.65 ms，第二组从 75.81 降到 71.04 ms，两对各自独立。

Windows 在加载模型前设置 `MAOMI_YOLO_WINDOWS_HIGH_QOS=1` 对整个进程生效，默认关闭。只控制进程电源节流的执行速度位。04 长测实际回读 Version、ControlMask、StateMask 为 1、1、0，亲和性保持 0、2、4、6。另在混合核上交替运行同一程序，三轮各 15 秒，目标为 30 FPS，从系统策略切换至 High QoS 后输出 10.78 → 29.56 FPS，选中覆盖率 36.16% → 99.11%，发送至输出 P95 为 298.1 → 76.7 ms，队列淘汰中位数 281 → 4 帧。[每轮结果](round2-results/mixed-cores.csv)反映这台 Windows 开发机的进程调度状态。

另一个实验每 12 层复用工作线程，调优集单轮 100 图单会话从 54.34 降至 52.70，双会话从 61.89 降至 58.58，双会话 P95 从 39.12 增至 57.68 ms。已撤回。实验代码和逐轮记录在 `experiment-grouped.txt`、`group-tune`。

[默认 Native AOT 专项记录](../Maomi.LLM.Yolo.KernelBenchmarks/AOT-ROUND2.md)覆盖 SSE2 6×8 内核、分段归约、张量误差、受控内存和 40 MiB 直接卷积。Windows 两个性能核、十张调优图，通用图一轮 P50 为 8,153.82 ms，SSE2 三轮合并为 86.69 ms，v3 为 29.86 ms。模型与首会话受控合计从 53,538,915 降为 46,161,059 字节，预热后采样工作集峰值从 117,477,376 增为 122,675,200 字节。Linux 两核同一段 180 帧视频按 5 FPS 选 30 帧，默认 AOT 单次 3.499 秒，v3 为 1.438 秒，均释放全部活动帧。默认 SSE2 和 v3 能使用的图像转换路径也不同。

## 正确性及量化取舍

[完整评分和留出集](round2-results/quality.csv)使用 COCOeval，导出分数 0.001，NMS IoU 0.70，上限 300，评估 maxDets 100。两端各自对照本机首轮，5,000 张图的全部 689,838 个预测均逐值一致。跨平台有 20 张图出现数值差异。按 0.25 再筛选，26,841 个同类框全部匹配，最小 IoU 0.999995，最大坐标差 0.00013，最大置信度差 0.0000019。全量低分框中有 40 个裁剪后面积为零的框，按 IoU 匹配时两边都记为未匹配，即使对同一份结果也如此。

| 路径 | AP | AP50 | 小 / 中 / 大 AP | TP / FP / FN，0.25、IoU 0.50 |
| --- | ---: | ---: | --- | --- |
| Intel 与 AMD 自动 FP32 | 0.36708764 | 0.51641232 | 0.177686 / 0.404930 / 0.518943 | 18,259 / 7,303 / 18,076 |
| Windows 禁 AVX 的 JIT | 0.36708768 | 0.51641229 | 0.177686 / 0.404930 / 0.518943 | 18,259 / 7,303 / 18,076 |
| ORT INT8 QDQ | 0.35379909 | 0.50018140 | 0.163682 / 0.390842 / 0.498452 | 17,524 / 6,890 / 18,811 |
| ORT QDQ 保留 FP32 检测头 | 0.35492037 | 0.50139648 | 0.165269 / 0.391545 / 0.501047 | 17,568 / 6,862 / 18,767 |

原生 FP32 的 Precision 为 0.714302，Recall 为 0.502518。禁用 AVX 的 JIT 复测 SSE2 计划，4,999 张图片至少有一个预测值变化。低分集合中 `000000002157.jpg` 有一个非零面积框未能匹配，两边分数均低于 0.003。0.25 时同类框全部匹配，最小 IoU 0.999981。实际默认 AOT 另做双平台消费和原始张量抽查，低预算直卷的十图最大坐标差为 0.003174，超出 0.001 的元素有 74 个，记录见专项报告。

ORT 1.20.1、ONNX 1.17.0、MinMax、逐通道有符号 INT8 卷积 QDQ。第一版保留 DFL 投影，第二版保留整个检测头。校准用 100 张独立调优图，这 100 张也包含在完整验证集中。剔除它们后的 4,900 张上，C# FP32、QDQ、QDQ 浮点头的 AP 分别为 0.367152、0.353989、0.355019，小目标 AP 为 0.177637、0.163854、0.165334。Intel 4P 各 100 图 × 3，C# FP32、ORT FP32、两种 QDQ 依次为 53.79、37.59、25.59、26.53 图/秒。两个实验均未达到 1.5 倍速度、AP 损失至多 0.003、小目标 AP 损失至多 0.005 的筛选条件，产品保留原生 C# FP32。

## 独立图片库

[图片专项报告](../Maomi.LLM.Image.Benchmarks/vision-2026-12-23-round2.md)给出两机不同指令集、目标尺寸、分配、尾延迟与回退条件。Intel 单线程从已解码 RGB、RGBA 生成 224 NCHW 的吞吐分别为 3,019 → 10,254 和 2,042 → 7,342 图/秒。不透明 RGBA 去 Alpha 为 28,882 → 43,337。AMD 默认 AVX-512 的 224 RGBA 为 5,087 → 7,760，224 RGB 为 9,582 → 9,312。试验 A 的普通双线性与补边退化超过 15%，已去掉预排放大路径。

Intel 四线程从 1,024 张 JPEG 到通用 640 张量，三轮中位数 4,119 → 3,953 张/秒，P99 为 2.067 → 2.863 ms。对相同二进制补做 [3,539 张 × 10 轮](round2-results/image-bulk.csv) 交替实验，吞吐 4,074.84 → 4,095.99，P99 为 3.105 → 3.221 ms。候选 6 胜 4 负，长批次吞吐接近，尾延迟仍较高。独立 JPEG 解码和模型专用 JPEG 到框分别计时。

Windows 704 张 × 3 种尺寸的完整像素和张量校验逐字节一致，3,859 个输入的操作哈希也相同。四个矩阵 54,528 对抽样值相等，附加长批次另核对 35,390 对。三种 ISA 配置各通过 23 项测试。Linux 大批次使用逐图抽样值。

## 从文件到直播

[中心采样与所有权](../VisionVideo/round2-sampling/README.md)记录逐像素等价条件。编码与输出几何均为 1920×1080、无旋转、正向行距、AVX2、YUV420P 或 YUVJ420P 时，可在原平面选择横纵坐标 3i+1，转换到 640×360 RGB，按照原始几何恢复坐标。普通读帧及不符合条件的输入走原转换路径。每帧写入 6,220,800 → 691,200 字节，准入仍须满足完整帧预算。不同大小帧切换时可连续淘汰多个等待帧，当前活动帧无法释放时保留等待帧。取消、计时器重用和队列释放均有验证。

- 开发组四段片源 × 三轮合计 360 个选中帧、6,306 个框逐字节一致。转换中位 1.479 → 0.518 ms/帧，检测组累计 CPU 79.42 → 80.64 秒。分段可并行，转换收益不能直接相加。
- [最终 Windows 配对](round2-results/offline.csv)在四个性能核上交替运行首轮和第二轮，MOT17-03 每轮全量 180 帧、5,007 个框，六次帧序、PTS 和框文件一致。吞吐中位数 56.22 → 57.80 FPS，进程 CPU 均为 64.50 ms/帧，队列 1 时活动 RGB 峰值由 12,441,600 降为 1,382,400 字节。结果包含两版程序的全部变化。
- [十分钟长测](round2-results/soak.csv)采用本机 RTSP/TCP 回放，每路 30 FPS 输入，H.264，队列 4，帧龄 750 ms，每路解码 1 线程。延迟使用同机单调时钟从写 socket 前到交付结果，按通道、连接代次与 RTP 时间戳关联。所有输出均匹配发送记录，PTS 用于媒体排序。没有物理摄像头曝光或采集时间。各组各跑一次 600 秒，短测另做三轮。

| 组别 | 解码 / 选中 / 输出 | 队列 / 过期 / 停止边界 | 输出 FPS | 发送至交付 P95 / P99 ms | 工作集第 2 / 10 分钟中位数，MiB |
| --- | --- | --- | ---: | --- | --- |
| Windows 03 候选，1×30 | 17,998 / 17,998 / 17,993 | 5 / 0 / 0 | 29.988 | 68.1 / 75.6 | 299.5 / 305.8 |
| Windows 04 最终，1×30 | 17,998 / 17,998 / 17,993 | 4 / 0 / 1 | 29.987 | 74.5 / 85.2 | 301.0 / 308.6 |
| AMD 03 最终，9×5 | 161,990 / 27,000 / 26,995 | 0 / 0 / 5 | 合计 44.989 | 最差 388.5 / 681.8 | 425.1 / 430.2 |

Windows 两次各发送 18,000 帧，覆盖已解码帧 99.972%。04 的 599 个完整媒体秒最低输出 26 帧，03 最低 25 帧。04 进程平均使用 2.07 核，工作集峰值 309.3 MiB，活动帧峰值 3,456,000 字节。03 使用早期集成版，04 采用最终构建，后者保有进程电源位回读记录。AMD 最慢一路平均 4.998 FPS，最低选中覆盖率 99.967%，相对所有解码帧的合计覆盖率为 16.67%，采样跳过 134,990 帧。各路完整媒体秒最低 5 帧。进程平均使用 3.68 核，工作集峰值 532.9 MiB。所有组均零解码失败、零重连，退出时活动帧与字节为零。工作集在观察窗口内仍有增长，数据只覆盖十分钟，无法据此推断全天驻留上限。

### 每路检测 5 FPS 的 AMD 四核容量

[四档矩阵](round2-results/capacity.csv)采用早期集成版，后续修正显式 AVX2 上限和不同尺寸交替时的队列行为。每档 3×30 秒，198 条逐路记录。判定取每轮每路输入至少 28.5 FPS、去首秒输出至少 4.75 FPS、选中覆盖至少 95%、发送至交付 P95 至多 750 ms、输出均匹配且退出零持有。源为同一 MOT17-03 的独立连接，1440p、2160p 是放大转码，RGB 最高 1080p。SDK 多路测试独立于 Web 直播两路的准入限制。

| 高度 | 通过 / 相邻失败路数 | 通过组最低稳态 FPS | 最低选中覆盖 | 最高 P95 ms |
| --- | --- | ---: | ---: | ---: |
| 720 | 10 / 11 | 4.993 | 99.33% | 646.9 |
| 1080 | 9 / 10 | 4.992 | 99.33% | 613.1 |
| 1440 | 7 / 8 | 5.026 | 99.33% | 619.8 |
| 2160 | 5 / 6 | 4.994 | 99.33% | 624.6 |

[最终版同步复测](round2-results/sync-final.csv)另做 57 条逐路记录，9 路通过，最差 P95 为 648.4 ms。10 路最低 4.718 FPS、92.67% 选中覆盖、最高 P95 994.8 ms，排队和过期分别丢 3、164 帧。[10 路错峰 20 ms](round2-results/phase.csv)最低 4.650 FPS、91.33%、1,004.1 ms，丢 8、149 帧。10 路需 50 次/秒，实测两组总吞吐中位数仅 46.80、46.91，继续调整相位无法弥补已观测到的算力缺口。不同内容、8 核、全核、故障注入和其他 FPS 档位见[首轮视频矩阵](../VisionVideo/README.md)。

## Kestrel 服务

[每轮 HTTP 记录](round2-results/http.csv)由真实客户端在独立核上发送 Base64 JPEG JSON，读完整个响应后记录。固定四核、四会话，1、2、4、8、16、32 并发各 100 张 × 3 轮。全局四个活动任务，图片等待至多 32 项、64 MiB、3 秒。每模型会话数由 `MAOMI_YOLO_MODEL_CONCURRENCY` 控制，默认 1。两端各完成 1,800 次普通请求。

| 并发 | Intel 成功图/秒 | Intel P50 / P95 / P99 ms | AMD 成功图/秒 | AMD P50 / P95 / P99 ms |
| ---: | ---: | --- | ---: | --- |
| 1 | 49.64 | 19.45 / 22.22 / 33.35 | 44.74 | 21.18 / 29.37 / 31.19 |
| 2 | 60.81 | 32.13 / 41.36 / 48.79 | 56.75 | 34.08 / 44.74 / 48.09 |
| 4 | 67.27 | 58.78 / 64.28 / 67.29 | 57.90 | 67.12 / 76.84 / 89.11 |
| 8 | 66.60 | 118.62 / 172.05 / 189.37 | 59.09 | 132.03 / 195.68 / 210.48 |
| 16 | 66.97 | 200.27 / 405.99 / 607.82 | 60.24 | 259.71 / 409.03 / 457.89 |
| 32 | 66.89 | 417.56 / 753.78 / 762.20 | 59.87 | 528.36 / 848.56 / 852.24 |

同时上传 MOT17-06，4 和 16 并发各 3 轮，双方各完成 600 张图和 6 段 84 帧录像，视频终态零持有。16 并发时每秒完成 49.09 / 43.98 张图，分母从准备视频上传到最后一个图片响应，含 50 ms 预留。等全部视频和图片响应结束的中位数分别为 2.79 / 3.13 秒。48、64 并发突发每档各 240 请求 × 3，Windows 成功 715、429 共 725，Linux 成功 360、429 共 1,080。成功吞吐计入整批墙钟，延迟统计只含成功请求。各组负载后的单图探测均为 200。

## 工程验收与复现

- Windows 与 Linux 各用独立包缓存消费本地 YOLO 包，JIT .NET 8–11、.NET 11 默认和 v3 AOT 的两种预算共 16 组通过。CLI 在 Windows JIT 和默认 AOT 各 57/57，Linux 各 55/55。测试包括图契约、同构微调、标量回退、非有限值、取消、释放及预算。
- 视频 Windows JIT 9 组、禁 AVX2 文件 1 组、v3 AOT 7 组、Web JIT 6 组通过。Linux 视频 JIT 9 组、默认及 v3 AOT 各 7 组通过。覆盖文件、PTS、所有权、重连与取消。9 个本地包检查 .NET 8–11 和两平台原生依赖，Yolo.Media 两端分别完成 JIT 和 AOT 独立消费。Windows 与 Linux Web v3 AOT 各完成 8 图和 84 帧混跑。
- 首轮提供数据准备、导出和跨框架完整步骤。以下命令假设已从仓库根目录准备 `artifacts/coco`、`artifacts/yolov8n`、`artifacts/video/clips`、Python 依赖及本地原生库。Python 3.12 用于汇总归档。每次测速指定新输出目录。额外量化与 raw 依赖已导出的调优、预热和测试张量。首轮归档与本轮归档按顺序解压到同一根目录可复核汇总。重新构建需要仓库源码、模型与测试数据。

~~~powershell
dotnet build benchmarks/VisionCpu -c Release -o artifacts/replay/cpu
dotnet build src/Maomi.LLM.Web -c Release -f net11.0 -o artifacts/replay/web
$runner = "artifacts/replay/cpu/Maomi.LLM.VisionCpu.dll"
python -B benchmarks/VisionCpu/round2_run.py $runner artifacts/replay/measure --tasks jpeg,full,http --web artifacts/replay/web/Maomi.LLM.Web.dll --clip artifacts/video/clips/MOT17-06-SDP.mp4 --high-qos
python -B benchmarks/VisionCpu/evaluate.py artifacts/replay/measure/full-r0
python -B benchmarks/VisionCpu/compare_builds.py $runner $runner artifacts/replay/qos --cpu 0,2,4,6,8,10,12,13 --threads 4 --count 100 --qos current
dotnet build benchmarks/VisionVideo -c Release -o artifacts/video/replay-build
$env:MAOMI_YOLO_WINDOWS_HIGH_QOS = "1"
python -B benchmarks/VisionVideo/run.py --model artifacts/yolov8n --name replay-04 --builds replay-build --live --mask 55 --server-cpus 16,17,18,19 --scenes 04 --threads 4 --queue 4 --matrix 1x30 --seconds 600
python -B benchmarks/VisionVideo/summarize.py artifacts/video/replay-04
~~~

Linux 传入自包含入口，检测追加 `--cpu 0,1,2,3 --client 4,5`，去掉 Windows 调度开关。视频回放用 CPU 4、5 推流，`--mask f --scenes 03 --annex-b --matrix 9x5,10x5 --seconds 30 --rounds 3`，错峰组另加 `--stagger-ms 20` 并只跑 10 路。生成 Annex B 数据和其他输入的命令见视频报告。

~~~powershell
dotnet $runner artifacts/yolov8n artifacts/coco tune0.txt artifacts/replay/calibration export 1 1 100
python -B benchmarks/VisionCpu/quantize_reference.py artifacts/replay/calibration artifacts/replay/qdq
python -B benchmarks/VisionCpu/quantize_reference.py artifacts/replay/calibration artifacts/replay/qdq-head --float-head
python -B benchmarks/VisionCpu/round2_run.py $runner artifacts/replay/raw-quant --tasks raw,quant --quant artifacts/replay --high-qos
python -B benchmarks/VisionCpu/holdout.py artifacts/replay/holdout artifacts/round2/win-complete/managed-c6-w4-r0 artifacts/round2/qdq-eval-all/ort-c6-w4-r0 artifacts/round2/qdq-head-eval-all/ort-c6-w4-r0
python -B benchmarks/VisionCpu/evaluate.py artifacts/replay/holdout/0 artifacts/replay/holdout/1 artifacts/replay/holdout/2
~~~

从现有两轮证据复核时，保留工作树的 `artifacts` 层级。先运行 `python -B benchmarks/VisionCpu/round2_summary.py`，再运行 `python -B benchmarks/VisionCpu/round2_charts.py F:/workspace/maomi-docs/docs`。脚本校验成对输入顺序、原始输出、逐图框、视频帧序与 PTS、HTTP 状态及混合视频完成标志。使用 `python -B benchmarks/VisionCpu/round2_archive.py F:/workspace/maomi-docs/docs` 生成本地 ZIP、逐文件构建清单和 SHA-256。原始输入按许可、来源和散列从首轮清单获取。嵌套 AOT 归档包含独立消费的本地测试包。发布、合并和部署交由用户检查后决定。

## 后续可验证的方向

1. 优先压缩 3×3 和 1×1 卷积的 CPU 时间。先对 4P 上权重面板复用和跨层任务唤醒分别采样，比较 1 与 4 会话的 CPU ms/图及 P95。现有数据缺少硬件内存带宽和 LLC 计数，不能据此断定硬件已饱和。
2. 10 路 1080p 需要同时降低解码和推理成本。对同一份输入按每路统计端到端 P95、有效交付与过期丢失，并保持 5 FPS 目标和解码质量。更长时间的真实摄像头、跨机网络和 24 小时驻留仍待验证。
3. 图片侧重点是长批次 JPEG 解码 P99 和 AMD 默认路径的 224 RGB 缩小。量化继续以独立留出集的小目标 AP 作筛选，当前两个候选没有上线依据。
