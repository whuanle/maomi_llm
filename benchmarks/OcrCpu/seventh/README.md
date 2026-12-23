# 第七轮 · Tiny FP32 金字塔卷积和 v4 侧转文字复核

[图表与结论](article.md)　[纯检测和整图](results/median.csv)　[八路 HTTP](results/http.csv)　[逐层耗时](results/profile.csv)　[识别精度](results/native-quality.csv)

## 实现和选型

- [TinyDetectorFp32](../../../src/Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32/TinyDetectorFp32.cs) 只为已核实 SHA-256 的 640×640 图绑定专用实现。节点 230、231、232 最近邻放大 8、4、2 倍，233 依次拼接这三组和原尺寸特征。每组 16 个通道。节点 234 采用 [Sliding](../../../src/Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32/Sliding.cs)，首末行补零，24 个像素一块，末块从 136 开始覆盖前一块的 8 个相同输出。每个线程从自己的起始行初始化，不读其他线程的输出。对完整 160 行条带，前 16 个通道仅算 60 行，接下来的 16 个仅算 120 行。最后 32 个计算全部 160 行。相对旧分块减少 21.875% 的卷积乘加，实际整图收益还取决于其他层、解码和文本框数。
- [ChannelMean](../../../src/Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32/ChannelMean.cs) 只绑定 13、45、77、101 和 133 五个节点。每个工作单元处理八个平面，转置 4×4 数据后按原像素顺序累加到两个四路 double 向量。固定 3×3 步幅 2 的节点 0 和 8 仍用 Spatial。
- [初筛](results/trials.csv)只看 RCTW-17。四核纯检测基线 122.75 张/秒，三行缓冲 125.31，八路标量均值 122.37，向量均值 126.73。最终版同时包含三行缓冲、两段部分和复用及向量均值。不能用这些测量相减估算部分和单项收益。识别裁剪基线 498.05 行/秒，门控整面板 495.81，CTC 整面板 495.13，两者合用 495.15。逐项文字、置信度和字符编号相同，未替换识别内核。
- [双向旋转](quality/README.md)只改 Helper 的显式调用，使用独占会话和临时 RGB 存储。[本机视觉模型复核](hybrid/README.md)是独立对照程序。两者的裁剪和计时范围不同。
- 余下热点是检测器节点 234、2 和 8。优先研究步幅 2 的行打包和单张检测的双线程调度。对多框长尾图，继续区分解码、识别、排队成本。保留独立包的预算、指令集回退和会话生命周期约束。

## 复现

从隔离工作树根目录执行。依赖[第六轮](../sixth/README.md)的模型、数据、TorchScript 桥、OpenVINO 和原版 f5addr、f5addrp、http/f5addr 宿主。Windows 11、i5-13600KF、.NET 11，固定 CPU 2 或 2/4/6/8，Release、关闭分层编译及 ReadyToRun。单轮一个进程，预热与正式图分离，正式图片同轮同序。纯网络预载输入，整图含读盘，HTTP 从内存请求开始。堆外、预载数据、框架和模型均计入进程工作集。纯检测 OpenVINO 使用 Python 驱动，两流四线程，Maomi 使用四个单线程会话。整图三方为 .NET 宿主各四流，包含各自的预后处理。参考宿主与 Maomi 分组串行测量，临界结果再用交替顺序复核。

使用新的输出目录。原始数据在 G:/ocr-seven，构建输出在 artifacts/ocr-cpu，部分构建目录是指向 G:/ocr-seven/builds 的本机目录链接。脚本会复用已有汇总，切换程序版本时须先换到新目录。det.py 在私有副本中恢复上轮 Spatial 和绑定，产品源码保持不变。

```powershell
$b = 'benchmarks/OcrCpu/seventh'
python "$b/rec/candidate.py" f7panel panel --build
python "$b/rec/candidate.py" f7ctc ctc --build
python "$b/rec/candidate.py" f7both panel ctc --build
python "$b/bench.py" recognition
python "$b/det.py" base ring mean vec
python "$b/bench.py" proof tune
python benchmarks/OcrCpu/build.py f7final
python "$b/bench.py" full det pages single
python "$b/service.py"
python "$b/references.py"
python "$b/confirm.py"
python "$b/service.py" --long
```

按 [quality](quality/README.md) 和 [hybrid](hybrid/README.md) 各完成一次实验，混合复核需加 `--review --rounds 3`。运行期间避免其他计时与编译工作。专包消费端新增三个 CPU 许可下的非整除分区对照，使用随机、稀疏、重复和右下边界四组输入，逐位核对普通 ONNX 的完整输出。

```powershell
$v = 'benchmarks/OcrCpu/validation'
python "$v/validate.py" all --name seven
python "$v/specialized.py" --name seven --only v6
python "$v/specialized.py" --name seven --only v6 --aot
python "$v/report.py" --name seven
python "$b/results.py"
python "$b/charts.py"
python "$b/publish_local.py"
python "$b/archive.py"
```

本机完成 120 份 Debug / Release 构建、15 个本地包、55 项消费端检查、110 次加载、10 组测试（含 Runtime 288 项）和 Tiny 独立包的四版本消费、禁用 AVX2、禁用全部硬件内在函数及 Windows x64 NativeAOT 验证。独立包本轮只重测修改过的 Tiny。详细日志在 artifacts/ocr-cpu/validation/seven。归档 artifacts/ocr-cpu/seventh/ocr-seven.zip 保存本轮代码、汇总、去文本逐项计时和校验清单，需结合工作树与模型使用。publish_local.py 仅修改相邻站点工作树。
