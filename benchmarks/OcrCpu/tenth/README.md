# 第十轮 · Tiny FP32 检测头

[实测结论](article.md) · [四核逐轮](results/matrix.csv) · [范围与中位数](results/median.csv) · [单核](results/one.csv) · [整图概率](results/proof.csv) · [产品检测](results/service.csv) · [整页宿主](results/document.csv)

## 改动与边界

[Sliding.cs](../../../src/Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32/Sliding.cs) 只绑定到 [TinyDetectorFp32](../../../src/Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32/TinyDetectorFp32.cs) 校验过的 640×640 FP32 图的第 234、235 号节点。固定图按 8×、4×、2×、1× 顺序拼接最近邻特征，每组 16 个通道，张量为 64×160×160。延续原有文件长度、SHA-256、图步数和 AVX2/FMA 检查。未改变模型格式、识别包、通用 ONNX 执行器和 CPU 调度。

对 3×3 卷积，若一行的连续八个输入都是 a，前后相邻输入分别为 p 和 q，那么三种横向窗口为 `[p,a,a]`、`[a,a,a]`、`[a,a,q]`。将这八个 a 缩为三个 a 后，三种窗口仍然齐全。只有相同的窗口可共用乘加，不能先将三个权重相加。

1. 每次压紧 8 个单元，得到 24 个位置，另读左右邻居。8× 输入有 20 个单元，分块起点 0、8、12。末块重算 4 个单元，邻居和计算顺序相同。每个单元的部分和 `[L,M,R]` 展开为 `[L,M,M,M,M,R]`，交给下一组的两个 4× 单元。每输出通道有 120 个位置。
2. 4× 输入有 40 个单元，分成 5 块，以 120 为上一阶段的通道间距。把每个新的 `[L,M,R]` 展开为 `[L,M,M,R]`，每输出通道恢复到 160 个位置。若错误地沿用 24 的块宽作通道间距，第二个输出通道就会读错。初版在单层逐位验证时发现并修正了这处错误。
3. 2× 和 1× 输入逐像素执行。七个块的起点为 0、24、48、72、96、120、136，最后一块重算八个像素。内部直接读取 NCHW，通道间距 25,600。图像边界只暂存三个带左右邻居的行块，每通道步长 28，访问范围 0 至 25。偏置只加一次，按通道、核行、核列累加，处理完 64 通道才做 ReLU。
4. 每个工作线程在分片首行独立重算两级部分和，8× 仅在行号模 8 为 2 至 6 时复用，4× 仅在行号模 4 为 2 时复用。取消检查仍在每行开始时执行。新内核临时栈数组合计 `(3×28×32 + 2×16×32 + 16×24 + 16×120 + 16×160)×4` 字节，即 33.5 KiB。比第九轮的 27 KiB 多 6.5 KiB，比本轮整行缓冲候选的 84.5 KiB 少 51 KiB。以上不含调用帧，未增加持久权重。

单个 160 行分片，前两组分别算 60、120 行。计入尾块重算，第九轮执行 `168×(16×60 + 16×120 + 32×160)`，第十轮执行 `72×16×60 + 120×16×120 + 168×32×160`，各乘 9 个核位置和 16 个输出通道。相当于 193,536,000 和 166,993,920 次标量乘加，减少 13.71%。任意分片从单元内部开始时需要额外重算，不能直接套用这个比例。

## 测量方法

- [单层](results/layer.csv)固定逻辑 CPU 2，随机种子 12345，按四个倍率生成合法的重复特征。对 160、1、7、13、31、8、16 行分片逐字节比较 409,600 个输出。再用 160、16、8 行三种分片，各轮换九次，每次六遍完整输出取均值。`compact` 整行暂存，`pad` 增大行距，`small` 每块复制，`scalar` 整行暂存并用标量组装取样向量。`direct` 内部直读并用 Gather，`direct-scalar` 内部直读并用标量组装。后两者非常接近。[两轮初筛](results/screen.csv)在 RCTW-17 上对比单会话、四会话，选用 direct-scalar。这批图片也用于正式计时，不能视作全新留出集。
- [上轮调度复测](results/recheck.csv)从快照构建第八轮和第九轮，双会话四轮交替，按轮比较相同顺序的输入。[四核正式复测](results/matrix.csv)中 base 表示第九轮，final 表示第十轮，ov 表示 OpenVINO 2026.5.1 静态 FP32，Python 驱动，复用缓冲。固定 Windows 11、i5-13600KF、逻辑 CPU 2、4、6、8，.NET 11 Release 关闭分层编译及 ReadyToRun。每轮轮换执行顺序。OpenVINO 采用 1×4、2×2、4×1，新旧专包共享四核预算。另固定 CPU 2 跑单核三轮。输入均预载，工作集含输入。P95、P99 用每轮最近秩，跨轮取中位数。
- 启动前采样 0.4 秒，loadBefore 和 loadMax 分别为所选逻辑 CPU 占用均值与最大值。cores 为进程 CPU 时间除以计时墙钟时间，短时间采样有量化误差。audit.py 分别统计所有配对、两端预采样均值均低于 25%、两端进程均用到至少 3.5 核以及二者交集。各组重叠，用于解释波动，主表保留全部轮次。
- [实图逐层耗时](results/nodes.csv)只在私有副本的 CompiledGraph.Execute 中插桩。单会话分别用一核和四核，跳过五张预热，记录 120 张图每段执行的起止节点与首个算子。一次融合调用只归给首节点。占比以所有已计时的区间为分母，包含各段内部调度和等待，不含模型外层的输入输出复制。每版每配置一次，专用于定位热点。
- [独立消费端](../../../tests/Maomi.LLM.Ocr.PpOcrV6.Tiny.Det.Fp32.Consumer/Program.cs)增加跨分块的高对比输入。核对普通 ONNX 路径与专包的概率位模式，覆盖三许可不均匀分片和并发交错。实图先独立落盘，同第七、九轮按图比对 SHA-256，正式计时不落盘。未重新测标注 F1 和 CER，已有评分及跨模型对照见[第六轮](../sixth/README.md)。
- HTTP 比较保持服务器、上传字节、四核、四活动页、RGB 复用和八个客户端一致，复制宿主后只替换 Tiny 检测程序集。检测为产品 Web，整页为本地 OcrHttp，识别使用 v4 FP32。按串行输出逐图核对坐标、顺序、框分数及整页的文字和置信度。长测单进程循环 RCTW-17 共 20 次，约每 100 毫秒采样一次进程工作集，分十个等时段报告。无法据此推断长期服务的内存上限。

## 复现

从独立工作树根目录运行。沿用[第六轮](../sixth/README.md)的数据、模型和参考环境、[第七轮](../seventh/README.md)及[第九轮](../ninth/README.md)的整图概率摘要。安装 psutil。实际测量目录为 G:/ocr-ten。重测时先将 bench.py 的 ROOT 指向一个新目录，避免重复读取旧缓存。脚本在 artifacts 下构建私有候选，baseline 保存改动前的专包文件。计时期间避免同时编译。

```powershell
$b = 'benchmarks/OcrCpu/tenth'
python "$b/trials.py" eight base recheck
python "$b/head.py" micro compact pad small scalar direct direct-scalar
python "$b/head.py" direct direct-scalar
python "$b/head.py" screen
python "$b/head.py" verify
python "$b/final.py" build proof matrix
python "$b/summary.py"
python "$b/web.py"
python "$b/final.py" one
python "$b/nodes.py"
python "$b/audit.py"
python "$b/charts.py"
$v = 'benchmarks/OcrCpu/validation'
python "$v/validate.py" all --name ten
python "$v/specialized.py" --name ten --only v6
python "$v/specialized.py" --name ten --only v6 --aot
python "$v/report.py" --name ten
python "$b/publish_local.py"
python benchmarks/OcrCpu/check_docs.py
python "$b/archive.py"
```

publish_local.py 只同步相邻的文档工作树。归档 artifacts/ocr-cpu/tenth/ocr-ten.zip 包含代码、汇总、逐请求数值、验证摘要及 SHA-256 清单。原图、模型、标注、文本预测和完整概率留在本机。

## 工程验收和下一步

.NET 8 至 11 的 Debug 和 Release 共 120 份产物，15 个本地包，55 项消费端验证，110 次加载和 10 组测试通过，Runtime 288 项全部通过。Tiny 独立消费端分别验证四个框架、禁用 AVX2、禁用硬件内在函数以及 win-x64 NativeAOT。正式源码再对七种分片核对单层输出，全部与基线一致。文档站 37 项测试通过。完整日志在 artifacts/ocr-cpu/validation/ten。

下一轮优先拆开单图路径中第 2 至 7、8 至 9 号卷积区间，按分片记录输入重排、计算和协作线程等待，先确认单会话 P95 回退能否重现。整页另按行宽与每页框数拆分识别等待，观察排队时间和跨页调度。现有验证限于这台 Intel Windows x64 机器，未据此推断其他 CPU 上两种取样方式的性能。
