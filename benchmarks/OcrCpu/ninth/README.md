# 第九轮 · Tiny FP32 双会话调度与 5×5 卷积

[图表与结论](article.md)　[五轮明细](results/matrix.csv)　[中位数和范围](results/median.csv)　[概率一致性](results/proof.csv)　[产品 Web](results/service.csv)

## 改动范围

- [TinyDetectorFp32](../../../src/Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32/TinyDetectorFp32.cs)仅为通过摘要校验并启用 AVX2/FMA 的固定图注册并行上限。每层开始时，优先分给本图的线程数为 `min(4, ceil(预算 / 活跃图片数))`，包含调用线程。四核双图时每张最多两条计算线程，闲置会话不占份额。三核双图时每张最多两条，额外线程仍须取得唯一空闲许可。不会为每张图单独创建线程池。
- [ImageOperations](../../../src/Maomi.LLM.Runtime.Onnx/ImageOperations.cs)增加内部可选的并行度回调，未注册的模型仍沿用原调度。[OnnxModel](../../../src/Maomi.LLM.Runtime.Onnx/OnnxModel.cs)在成功取得 CPU 许可后进入计数范围。普通输出与消费末层 logits 的路径共用计数，异常和取消均用 finally 归还。计数按同一加载计划共享，两个独立加载的模型仍由其底层调度器统一限制。回调只影响下一层可借用的线程上限，无法强制回收当前层已经取得的许可。
- [Depthwise5](../../../src/Maomi.LLM.Runtime.Ocr.PpOcrV6.Tiny.Det.Fp32/Depthwise5.cs)只处理 80、160 两种宽度的 64 通道特征。每个 80 像素分组分成十个 AVX2 向量，五行窗口和左右各两个零像素保持不变。末次加载的右端恰好落在缓冲最后一个元素。十个独立累加器共享权重广播，维持原来的偏置及 25 次乘加顺序。无需额外权重或工作区。
- [独立消费测试](../../../tests/Maomi.LLM.Ocr.PpOcrV6.Tiny.Det.Fp32.Consumer/Program.cs)增加三许可、四许可下两会话同步起跑，轮换随机图、稀疏图、重复行与右下角边界，随后单会话再次运行。检查全图位模式、许可、排队数及内存预算。原有两许可满载、取消、模型关闭、禁用指令集路径仍运行。

## 如何读实验

- [trace](results/trace.csv) 与 [aftertrace](results/aftertrace.csv) 是插桩运行，包含五次预热和 120 次正式推理。只记录进入并行分派的层。participants 表示至少领取过一个非空分块的线程数，时间上不一定重叠。主线程最后一次领取到空区间后到所有协作者退出的时间记为 join_us。包含同步与调度开销，不能直接当作闲置 CPU 时间。同一请求的串行回退不在此分母内。双图时层耗时会重叠。
- [固定上限](results/scan.csv)中的 two、two-fine、two-coarse 每个会话最多两线程，每线程分别约 5、10、2 个分块。[动态上限](results/share.csv)中的 even 和 large 改成按活跃图片数取整除，large 另外加大双线程分块。最终版用向上取整，防止三核双图时漏用空闲许可。
- [其他候选](results/pack.csv)包括按行重排中间张量、最大池化末尾向量化和先大后小分块。重排实验依赖这份图中相邻两个专用范围都能绑定。未把此假设引入产品。[跨层保留工作线程](results/teamtest.csv)可能减少频繁领取工作，也会在层间占用预算，部分轮次尾延迟恶化，保留在私有实验目录。
- [分组宽度](results/depth.csv)中 ten 只把两层 5×5 卷积的每组像素由 40 改到 80，ten-pool 还改了最大池化尾部。仅保留十向量卷积。[独立卷积](results/layer.csv)的 0 和 1 分别是原版和十向量版，使用固定随机种子的稠密数据。实图的完整网络计时另列。
- [五轮对照](results/matrix.csv)均预载输入，单进程一次测试，固定 CPU 2、4、6、8，Windows 11、i5-13600KF、.NET 11 Release，关闭分层编译与 ReadyToRun。OpenVINO 2026.5.1 使用静态 FP32、Python 驱动及缓冲复用，按 1×4、2×2、4×1 配置。每轮按同一随机种子重排图片，轮换三个被测版本的执行顺序。P95 用每轮最近秩，跨轮取中位数。over20ms 是五轮所有单次耗时中超过 20 毫秒的数量，供复核延迟分布。峰值工作集包含预载输入。所有低占用轮次均保留。
- [独立双会话复测](results/paired.csv)采用第 6 到 9 个随机顺序，每轮分别用新旧版本处理相同图片，先后次序为旧新、新旧、新旧、旧新。每次启动前按 0.5 秒采样四个目标逻辑 CPU，连续最多五次。若单次四个读数均低于 25% 则提前结束等待。loadBefore、loadMax 是启动前最后一次采样的均值和最大值。即使负载没有下降也照常测试并保留该轮。详细差值见[逐对比较](results/pairs.csv)。
- [HTTP](results/service.csv)测的是产品检测接口，八客户端、四个 Tiny 会话，开启 RGB 复用，直接发送二进制图片。外层 OcrDispatcher 在高并发时分配单核，孤立请求可借用全部许可。它与纯网络双会话实验的调度条件不同。

## 复现

从独立工作树根目录执行。依赖[第六轮数据和参考环境](../sixth/README.md)及[第七轮](../seventh/README.md)、[第八轮](../eighth/README.md)保存的概率摘要。原始测量目录 G:/ocr-nine。重新测量需将 bench.py 的 ROOT 设为空目录，避免复用已有结果。构建和计时串行执行。baseline 下的文本快照用于私有构建，运行候选不会覆盖产品源码。

```powershell
$b = 'benchmarks/OcrCpu/ninth'
python "$b/trials.py" profile trace base two two-fine two-coarse scan
python "$b/policy.py" even large test
python "$b/packing.py" row pool step row-pool test
python "$b/team.py" team step-team hybrid test
python "$b/depth.py" ten ten-pool test
python "$b/layer.py"
python "$b/final.py" build proof matrix
python "$b/trials.py" after
python "$b/paired.py"
python "$b/web.py"
python "$b/summary.py"
python "$b/charts.py"
$v = 'benchmarks/OcrCpu/validation'
python "$v/validate.py" all --name nine
python "$v/specialized.py" --name nine --only v6
python "$v/specialized.py" --name nine --only v6 --aot
python "$v/report.py" --name nine
python "$b/publish_local.py"
python benchmarks/OcrCpu/check_docs.py
python "$b/archive.py"
```

归档 artifacts/ocr-cpu/ninth/ocr-nine.zip 保存本轮汇总、改动源码、去文本逐请求计时、验证摘要与校验清单。照片、标签、模型和完整预测留在本机。publish_local.py 仅更新相邻文档工作树。

## 工程验收

在独立工作树生成 120 份 .NET 8、9、10、11 的 Debug / Release 构建产物，15 个包只打到本地源。55 项消费端验证、110 次加载、10 组集成及运行时测试通过，含 Runtime 288 项。另用 Tiny 独立消费项目验证四个目标框架、禁用 AVX2、禁用全部硬件内在函数和 Windows x64 NativeAOT。详细日志见 artifacts/ocr-cpu/validation/nine。每组评分取同一批图，不将不同会话数的重复测量视作新增样本。

后续优先在空闲机器复核双会话长尾。对高负载再按实际取得的计算时间检查请求间的公平性，区分被系统抢占的时间和协作线程的汇合时间。现有插桩只给出调用线程停止领块到整层返回的墙钟差，不能测出每次系统抢占的持续时间。
