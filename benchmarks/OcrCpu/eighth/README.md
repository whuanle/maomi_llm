# 第八轮 · Tiny FP32 多核检测与 HTTP 工作集

[图表和结论](article.md)　[三轮原始数值](results/final.csv)　[概率核验](results/proof.csv)　[产品检测](results/combined-web.csv)　[整图宿主](results/combined-doc.csv)

## 实现与取舍

- [固定图绑定](../../../src/Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32/TinyDetectorFp32.cs)检查模型摘要、图长度、FP32 策略、AVX2 和 FMA。13 个门控投影中，37、69、125 改变通道数，保留原路径。其余十个尝试连同 Add 一起绑定，范围跨越张量复用或中间值还被外部消费时退回短范围。每个 24 像素块从已打包的原输入取残差，末块按四通道先读再写。重复行仅复用本线程已完成的输出。
- [ChannelMean](../../../src/Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32/ChannelMean.cs)在节点 173、181、214、223 上按八通道划分任务。每次转置四个通道、四个像素，沿通道向量化，保留 FP32 加法顺序。第七轮的五个 ReduceMean 继续使用 double。
- [拆分实验](results/compare.csv)单会话基线、只合并残差、只改池化、组合的中位吞吐分别为 108.31、113.98、116.00、120.58 张/秒。四会话分别为 132.24、136.33、128.13、136.73。池化单项四会话没有胜出，组合改善了单图表现。交错加载、八行分区、激活展开和 Stem 复用均未稳定改善两类负载。
- 节点 10 到 11 数组重叠，原先的专用点卷积绑定未成功。扩大到 8 至 11 能避开重叠，却改变了 16 输入通道点卷积的累加精度。首图最大概率偏差约 1.23e-5。保留 double 后 120 张 RCTW 全图逐位通过，单会话 117.26 → 117.89、四会话 137.18 → 138.18，P95 均略升。两种候选只保留在 [bridge.py](bridge.py) 中。
- [Web 上传](../../../src/Maomi.LLM.Web/OcrUpload.cs)把 16 个缓冲租约与 CPU 许可分开。每次只把实际字节范围传给解码器，消费结束再清零归还。限制适用于读取和消费全程，缓冲池会保留部分空闲数组。JSON 和二进制请求共用推理、认证和响应。上线参数见 [Web README](../../../src/Maomi.LLM.Web/README.md)。整图二进制接口仅用于基准程序。
- [诊断记录](diagnostics/)保留第一次整图测试的 JSON 半组。首次编译时项目先判断 OCR_RAW 再定义 OcrRoot，二进制预热得到 404。修正顺序后完整重跑，正式统计只使用 document、long 两组。第七轮内核与第八轮内核的 HTTP 结果分列。

## 复现

从独立工作树根目录执行，沿用[第六轮](../sixth/README.md)输入、参考环境和模型以及[第七轮](../seventh/README.md)完整概率摘要。Windows 11、i5-13600KF、CPU 2/4/6/8、.NET 11 Release，关闭分层编译与 ReadyToRun。OpenVINO 2026.5.1 静态图，FP32，Python 驱动复用输入输出。Maomi 在四个 CPU 许可内并行，许可高水位和退出时占用均校验。OpenVINO 分别为 1×4、2×2、4×1。各轮同图同序，奇数轮反向切换测试顺序。吞吐按整轮墙钟时间计，P95 按最近秩计。数据预载会计入进程峰值。

脚本默认复用 G:/ocr-eight 下已有命令结果。新测量请在 bench.py 中指定空的 ROOT。模型与图片留在本机。请分开执行计时和构建。

```powershell
$b = 'benchmarks/OcrCpu/eighth'
python "$b/final.py" base build proof
python "$b/bench.py" scan
python "$b/trials.py" spatial align gate stem spatial-align-stem tune
python "$b/pyramid.py" inspect probe skip pool skip-pool compare
python "$b/bridge.py" bridge wide compare
python "$b/final.py" matrix
python "$b/uploads.py" hosts webtest document long combined extended
$v = 'benchmarks/OcrCpu/validation'
python "$v/validate.py" all --name eight
python "$v/specialized.py" --name eight --only v6
python "$v/specialized.py" --name eight --only v6 --aot
python "$v/report.py" --name eight
python "$b/charts.py"
python "$b/publish_local.py"
python benchmarks/OcrCpu/check_docs.py
python "$b/archive.py"
```

本机输出位于 G:/ocr-eight，构建及加载检查经 artifacts/ocr-cpu/validation/eight 链接到该盘。120 份 Debug / Release 构建、15 个本地包、55 项消费端检查、110 次加载和 10 组测试通过，含 Runtime 288 项。Tiny 独立包另测 .NET 8 至 11、禁用 AVX2、禁用硬件内在函数及 Windows x64 NativeAOT。专包对照用随机、稀疏、重复行和右下角边界，含三许可不均匀分区及会话释放。归档 artifacts/ocr-cpu/eighth/ocr-eight.zip 包含源码、汇总、去文本逐请求计时和 SHA-256 清单，结合工作树复现。publish_local.py 只更新相邻文档工作树。

下一步优先给双会话记录每层任务领取、等待和尾部空闲，比较每会话固定两核和共享四核。四会话还可研究节点 2、8 和 234 的带宽。纯检测距领先 OpenVINO 20% 的目标仍有差距。
