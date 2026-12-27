# YOLOv8n 四核 JPEG 到检测框

2026-12-27，Windows 11 x64，i5-13600KF，.NET 11 Release。新版六轮吞吐中位数 **58.50 FPS**，比同期旧版提高 17.4%，比 ORT .NET 提高 57.9%。新版六轮分别为 56.15、60.90、58.42、56.30、58.58、59.99 FPS。六轮的吞吐、P95 和单图 CPU 耗时都优于两组对照，只有一轮超过 60 FPS。

| 版本 | FPS | P50 ms | P95 ms | CPU ms/图 | 峰值工作集 MiB | 推理 ms |
|---|---:|---:|---:|---:|---:|---:|
| 上轮 Maomi | 49.83 | 18.94 | 23.98 | 64.14 | 149.14 | 16.21 |
| 本轮 Maomi | 58.50 | 16.59 | 20.58 | 58.36 | 149.21 | 13.81 |
| ORT .NET 1.23.2 | 37.06 | 26.03 | 32.05 | 105.63 | 188.76 | 23.08 |

[逐轮数据](metrics.csv) 中 final1、final2 各三轮，每列独立取六轮中位数。每轮单进程、单会话、四线程，绑定逻辑处理器 0、2、4、6，关闭分层编译，开启 ReadyToRun。三个进程轮换先后顺序。每轮预热后计时 100 张预载 COCO val2017 JPEG，从 Skia 解码到 RGB24、640×640 补边归一化、推理、NMS 和坐标还原。置信度 0.25，IoU 0.45。吞吐按整批墙钟计算，P50 和 P95 取最近秩，分段取每轮中位数。机器有后台负载，旧版本次的 49.83 FPS 低于[上轮复测](../../CommunityCpu/README.md)的 55.05 FPS。

## 耗时和输出

- 网络耗时降低 2.39 ms。AVX2 直接卷积每次覆盖五个位置，Winograd 每次计算五块相邻的 2×2 输出，整除宽度 20、40、80。20×20 的每对输出行拆成两个独立的十列任务，四个线程可均分 20 个任务。SiLU 同时检查两个向量的指数范围，极端输入沿用逐向量回退。新版的解码、预处理和后处理分别为 2.32、0.22 和 0.17 ms。
- 会话工作区起始位置对齐到 64 字节，允许 GC 移动。两版受控峰值均为 46,161,059 字节。先前的固定工作区实验 pinned1、pinned2 分别测得 48.73、56.68 FPS，峰值工作集为 161.20、160.40 MiB，比同期旧版高约 11 MiB。两批慢轮均保留在明细中。
- 每批重放 test0、test1、test2 各前 100 张，两批共 600 次、280 张不同图片。两版 Maomi 的 3,054 个框在顺序、类别、置信度和坐标上完全一致。与 ORT 按类别和 IoU 一对一匹配，双方未配对均为零，最低 IoU 为 0.999988945，最大置信度差为 0.00000284，最大坐标差为 0.00043 像素。
- 每轮另取前五张比较完整的 84×8400 FP32 预测，30 份均与旧版逐字节一致。单线程、禁用 AVX2 各另验五份，也逐字节一致。.NET 8 至 11 类库构建和 .NET 11 常规回归通过。真实模型内核测试覆盖默认、禁用 AVX2 和禁用全部硬件内在函数。

## 复测

在仓库根目录执行。旧版使用 92cdc29 对应的冻结构建，默认位于 G:/community-cpu-1227/p2/win-vision，另一路径可用 --old 指定 DLL。按[输入说明](../README.md)准备模型及 COCO 清单，--data 指向包含 yolov8n 和 coco 的目录。Python 需要 psutil 和 numpy。脚本按批输出 metrics.csv 和各轮核对结果 verify-*.json。归档表以 batch 区分批次，核对值附在 new 行。

~~~powershell
dotnet build benchmarks/VisionCpu -c Release -m:2 -p:NuGetAudit=false -p:IsPackable=false -o artifacts/vis
python -B benchmarks/VisionCpu/round4/measure.py artifacts/final1
python -B benchmarks/VisionCpu/round4/measure.py artifacts/final2
~~~
