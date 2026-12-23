# YOLOv8n 检测头写回优化 · 2026-12-23

在[第二轮](ROUND2.md)基础上，静态 640 × 640 FP32 模型的三个检测头按 4 个相邻位置、8 个类别一组计算。AVX 在寄存器内转置分数，每次连续写入同一类别的 4 个值。80、40、20 三种行宽均可整分。无 AVX 时沿用逐元素写回。输出形状为 `[1,84,8400]`，各类别都经过原有 Sigmoid。

## Intel 短测

i5-13600KF，Windows 11，.NET 11 Release，绑定 0、2、4、6，High QoS，关闭分层编译。新旧版本交替执行三轮，顺序为旧新、新旧、旧新。吞吐和各轮分位数均取三轮中位数。

| 指标 | 第二轮版本 | 收尾版本 | 变化 |
| --- | ---: | ---: | ---: |
| 1 线程，三个检测头合计，ms | 1.3826 | 0.9108 | −34.1% |
| 4 线程，三个检测头合计，ms | 0.4550 | 0.2869 | −36.9% |
| 4 线程，单会话 JPEG 到框，图/秒 | 53.81 | 54.80 | +1.8% |
| 4 线程，四会话 JPEG 到框，图/秒 | 66.77 | 67.91 | +1.7% |
| 单会话 P95 / P99，ms | 19.97 / 22.82 | 19.39 / 19.53 | |
| 四会话 P95 / P99，ms | 63.17 / 65.09 | 63.77 / 66.84 | |

单会话三轮吞吐均提高，四会话有两轮提高，一轮从 66.77 降至 66.35 图/秒，尾延迟也有波动。逐层计时每轮另采 3 次，每次相加三个 decode 层的墙钟，表中取 9 次中位数。相同进程的短内核测试每轮预热 3 次后计 15 次，四线程整图 Run 的轮中位数再取中位数为 15.784 → 15.857 ms。单独用 3 × 100 张真实预处理张量测收尾版，按每轮 100 除以推理秒数得到 65.05、63.92、66.76 图/秒。整图收益以配对 JPEG 结果为准。

[逐轮检测与各阶段耗时](final-results/detection.csv) · [分层计时](final-results/layers.csv) · [张量推理](final-results/raw.csv) · [输出散列核对](final-results/raw-checks.csv)

## 正确性与范围

- 每轮取 test0、test1、test2 对应清单的前 100 张，跨轮共 280 张不同图片。单会话和四会话共 600 对输入逐项比较文件名、框顺序、类别、分数和坐标，全部一致。置信度 0.25、IoU 0.45、最多 300 框。
- 每轮前 5 份完整 FP32 输出与首轮留档逐字节一致。逐层测试也在新旧版本间核对了 3 份输入的完整输出散列。分别关闭 AVX、AVX2 后，各另取 1 份完整输出做新旧逐字节比较，均通过。
- .NET 8、9、10、11 类库 Release 构建零警告、零错误。.NET 11 常规回归和默认、禁用 AVX、禁用 AVX2、禁用硬件内在函数四组模型测试通过。
- 本次范围为 Windows Intel 短测。AMD、AOT、全量 5,000 张 COCO AP、图片库与 RTSP 的数据见前两轮。24 小时驻留测试已取消。

## 复核

本地增量包 `artifacts/vision-cpu-final-20261223.zip` 保存本次源码、构建标识、脚本、逐图结果、分层计时、原始张量和回归日志。解压后查看 `artifacts/final-pass/ab/trials.csv`、`layers.csv` 和 `raw-checks.csv`。完整输入与运行环境按[首轮清单](README.md)准备。运行目录需使用新路径，以下示例在已保留第二轮构建的工作树执行。

~~~powershell
dotnet build benchmarks/VisionCpu -c Release -o artifacts/replay-final/current
$old = "artifacts/round2/r2final/Maomi.LLM.VisionCpu.dll"
$new = "artifacts/replay-final/current/Maomi.LLM.VisionCpu.dll"
python -B benchmarks/VisionCpu/compare_builds.py $old $new artifacts/replay-final/ab --cpu 0,2,4,6 --threads 4 --count 100 --workers 1,4 --qos both
python -B benchmarks/VisionCpu/round2_run.py $new artifacts/replay-final/raw --tasks raw --high-qos
~~~

收尾版 `YoloV8Inference.cs` SHA-256 为 `74b0479470a67de5d0356a1f34e941c6f82ea27dc3a08b5208fe252ff8970e52`。模型程序集 SHA-256 为 `c0ceab45b3f279daec5684449bb0640e91f0df23255689165748cd6a51edd813`，第二轮为 `3f4fa17bd098eb072fe5c572a8032b24e97cdb8dc71a38a94d4e92ce697db0d2`。
