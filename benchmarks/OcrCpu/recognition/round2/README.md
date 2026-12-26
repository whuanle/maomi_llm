# 第二轮 OCR 行识别 CPU 实测

2026-12-26，Windows x64，i5-13600KF，.NET SDK 11.0.100，Release。基线 e7c6d5e，优化代码 29823c6。记录在 [逐轮数据](runs.csv) 和 [逐模型质量](quality.csv)。本次没有更换权重、字典、累计精度或公共 API。

## 为什么旧表的速度差距大

[VM 单行数据](../../vm/results/ocr-vm-lines.csv)来自 Linux 四核虚拟机。以下追溯的是当时 Bench 的真实调用路径。旧表每种型号仅一轮，本次所有增幅均按同机 A/B 计算。

| 目录条目 | 加载及执行 | 字典与结果 |
|---|---|---|
| pp-ocrv6-tiny-rec | SimdPaddleOCR 发布的 rec.onnx，LoadOnnx + CreateTop1Session，显式允许 FP32 FMA，原图 219 个节点 | ppocr_keys.txt 加首尾空白占位和空格共 6906 类，163 行完全正确 |
| Tiny Safetensors、GGUF F16/F32 | PpOcrV6Runtime.Load 找不到 SVTR 配置时委托 PaddleCtcModule。RecognitionSource 按名字绑定卷积、归一化和线性层，装入派生自上述 ONNX 的 114 节点固定图 | 内嵌 6906 类，161 行完全正确 |
| V5 Mobile ONNX | original.onnx，LoadOnnx + CreateTop1Session，显式允许 FP32 FMA，原图 578 个节点 | 18385 类，161 行完全正确 |
| V5 Mobile Safetensors | PpOcrV5Runtime.Load，RecognitionSource 合并 LCNetV3 的对称、中心和跳连分支，转置线性权重，装入 309 节点固定图 | 内嵌 18385 类，161 行完全正确。目录未列 V5 GGUF |
| Small / Medium 各四种格式 | PpOcrV6Runtime.Load → V6Profile → SvtrRecognitionSession。ONNX 直接加载，其他三种由 SvtrWeights 绑定到对应的 small.graph 或 medium.graph，统一走 FP32 OnnxTop1Session | svtr-characters.json 共 18710 类，分别 165 和 171 行完全正确 |

以上均将 RGB24 转成归一化 BGR，输入为 [1,3,48,320]，不足宽度补零，输出 40 个时间步。Tiny/V5 遇到按比例缩放后超过 320 的行抛 InputLimitExceeded，SVTR 则保留整行缩放至 320。Tiny 和 V5 各自两条路径的字典仅 0 号占位名有差异，解码均跳过该类。F16 权重加载时扩展为 FP32。固定图的 OwnedRecognitionSession 在这两个系列没有专用 FP32 计划，默认走 NCHW、双精度累加、严格 Top1 路径。ONNX 的核选择、融合及 Softmax 策略不同。VM 的 265 对 92、68 对 28 行/秒混合了执行计划、算术和导出权重的差异，无法从该表单独推导文件格式的开销。Tiny 两条路径都有 18 次编辑，但完全正确的行数不同。

## 热点和改动

基线临时逐节点计时，取末 20 行每节点中位数再求和，含融合节点的耗时记入首节点。默认分层编译下 Tiny 约 11.1 ms 中卷积占 6.9 ms，Erf 占 1.33 ms，空间均值占 0.62 ms。V5 约 35.8 ms 中卷积占 24.4 ms，投影占 5.8 ms。Small 和 Medium 的卷积分别约 15.4/21.4 ms、95.3/110.0 ms。诊断插桩已撤掉。关闭分层编译时 Tiny 的 Erf 在该机上会显著变慢，未混入正式结果。

- Tiny 和 V5 的折叠图启用已有的双精度打包 1×1 卷积，核对所有通道的重复列后才复用计算。V5 的仿射 HardSwish 复用原融合实现，观察器和截断前缀仍可见原节点。
- Tiny 第二个步长 2 的 3×3 卷积按 OIHW 顺序把三行窗口送入严格 1×1 内核。用图中 253440 字节闲置空间，按包含端点的生命周期检查所有活跃缓冲。首版只查图尾，实际偏移和缩短后的工作区都为 1290240，触发回退，单/四会话吞吐仅提升 16.4%/8.6%。最终版还检查输出后的空隙。空间均值按连续平面交给保持双精度求和顺序的 RowMean。
- Medium 的 MaxPool 使原图保留 NCHW。为通过摘要校验的四种 Medium 图绑定 80 列的无偏置 1×1 卷积。每块至多 256 通道、24 像素和 4 个输出，使用 24 KiB 栈缓冲，按原顺序执行 FP32 FMA，随后仍由图执行 Add。仅 AVX2/FMA 分派启用。Small 未绑定新内核。

## 同机 A/B

全量 176 行共 1035 个字符。每次新进程，每会话加载独立模型，先各跑最后 10 行，屏障后按行号轮转处理同一份 176 行。会话数为 4 时总量仍为 176。进程亲和掩码 0x55，逻辑处理器 0、2、4、6。DOTNET_PROCESSOR_COUNT=2，四会话使用四个独立长任务。每档顺序为 AB、BA、AB，表列每指标独立的三轮中位数。吞吐按墙钟计算，P95 为逐行调用近秩分位数，CPU 为计时段内进程 CPU 时间，峰值为进程从启动到输出前的最大工作集，包含加载。其他核心有并行任务，频率及共享缓存存在波动。

| 模型 | 会话 | 行/秒 A → B | 增幅 | P95 ms A → B | CPU 时间变化 | 峰值变化 |
|---|---:|---:|---:|---:|---:|---:|
| Tiny Safetensors | 1 | 86.54 → 114.14 | +31.9% | 12.48 → 10.42 | −22.4% | +0.3% |
| | 4 | 271.36 → 403.81 | +48.8% | 19.18 → 13.08 | −28.0% | +0.3% |
| Tiny GGUF F16 | 1 | 86.59 → 113.96 | +31.6% | 12.95 → 10.60 | −22.0% | +0.2% |
| | 4 | 299.11 → 346.17 | +15.7% | 16.52 → 14.59 | −18.2% | −0.3% |
| Tiny GGUF F32 | 1 | 84.62 → 109.69 | +29.6% | 14.94 → 11.57 | −22.6% | +0.5% |
| | 4 | 308.50 → 380.15 | +23.2% | 16.69 → 13.24 | −24.2% | −0.4% |
| V5 Mobile Safetensors | 1 | 27.08 → 33.33 | +23.1% | 40.19 → 35.31 | −19.2% | +0.2% |
| | 4 | 104.33 → 122.38 | +17.3% | 41.85 → 40.59 | −19.8% | +5.2% |
| Medium Safetensors | 1 | 8.86 → 10.96 | +23.7% | 120.17 → 102.94 | −18.9% | −1.1% |
| | 4 | 33.48 → 41.32 | +23.4% | 123.51 → 108.55 | −17.9% | −0.4% |
| Small Safetensors | 1 | 44.49 → 44.32 | −0.4% | 25.37 → 25.59 | 0.0% | −0.2% |
| | 4 | 166.71 → 162.25 | −2.7% | 27.25 → 29.04 | +1.2% | 0.0% |

改动路径均超过 10% 吞吐门槛，单路、P95、CPU 与峰值均在门槛内。V5 和 Tiny 的部分 GGUF 档没有达到 30% 期望。Small 四会话作为未优化对照，首组三轮吞吐 −2.2%、P95 +9.6%，追加同顺序三轮为 −4.3%、+1.8%。表中合并全部六轮，P95 +6.6% 超过 5% 门槛，该对照不能判为完全稳定。V5、Medium 和 Small 首组在 Tiny 最后一次专属工作区改动前测得，Tiny 使用最终三轮。

### 集成后的 Small 对照

合入检测、识别和 Pleias 后，按前述 CPU 设置用集成版本重新构建 Lines，单独跑 Small Safetensors 四会话六轮。命令在下文的 recheck 参数后加 `--rounds 6`，换用新输出目录。[逐轮数据](integrated-small.csv)中吞吐从 167.39 降至 165.73 行/秒（−1.0%），P95 从 27.51 升至 29.54 ms（+7.4%），CPU 用时 −0.6%，峰值几乎不变。所有输出摘要一致。Small 识别未绑定新的 Medium 投影，但本次仍未通过 5% 延迟门槛。并行任务共享内存和缓存，这组数据不足以确定原因。

## 质量与复现

14 个条目各自比较 A/B 的逐行文本、字符 ID、逐字概率和平均置信度，176 行全部一致。Tiny 两条路径的 CER 均为 1.7391%，V5 为 1.6425%，Small 为 1.1594%，Medium 为 0.5797%。check 模式另测 1×48、全零 320×48、640×48 超宽、中英、重复输入、预取消和取消后复用。摘要是按键排序的 JSON 计算 SHA-256，包含参考文本和行名。未对非 Safetensors 的 Medium 或 ONNX 对照做三轮性能结论。

[整页对照](pages.csv)固定使用 Tiny 检测器，沿用 VM 的居中扩高裁剪逻辑。四个 Safetensors 识别器各处理 4 页、53 个框，坐标和完整识别结果均相同。额外格式、边界和整页校验在逻辑处理器 8/9 与其他任务共享时单轮执行，耗时波动较大，Tiny 和 Medium 整页总时间有上升。这些记录仅能验证结果一致，无法据此确认整页加速。每页计时含检测、裁剪和识别，排除文件解码，单独预热同页一次。

在仓库根目录使用下面的命令。A 为 e7c6d5e 的独立工作树，需先复制本目录的 Lines.csproj 和 Program.cs 到相同位置。B 为含本提交的代码。每个模型目录由 catalog.json 的 ID 命名。整页模式还要在 models 上级提供 agenda.png、order.png、page-0.png、page-1.png。

~~~powershell
$dir = 'benchmarks/OcrCpu/recognition/round2'
$m = 'F:/workspace/maomi_llm/artifacts/ocr-article-463f4eee/OcrDemo/models'
$d = 'F:/workspace/maomi_llm/artifacts/ocr-sequence/measurements/data'
$env:DOTNET_PROCESSOR_COUNT = '2'
dotnet build "$A/$dir/Lines.csproj" -c Release -o artifacts/rec-base
dotnet build "$dir/Lines.csproj" -c Release -o artifacts/rec-final
$ab = @($m,$d,'artifacts/rec-base/Lines.dll','artifacts/rec-final/Lines.dll')
$main = @('pp-ocrv6-medium-rec-safetensors','pp-ocrv5-mobile-rec-safetensors','pp-ocrv6-tiny-rec-safetensors','pp-ocrv6-small-rec-safetensors')
$timed = $main + @('pp-ocrv6-tiny-rec-gguf-f16','pp-ocrv6-tiny-rec-gguf-f32')
$other = @('pp-ocrv6-tiny-rec','pp-ocrv5-mobile-rec-onnx','pp-ocrv6-small-rec-onnx','pp-ocrv6-small-rec-gguf-f16','pp-ocrv6-small-rec-gguf-f32','pp-ocrv6-medium-rec-onnx','pp-ocrv6-medium-rec-gguf-f16','pp-ocrv6-medium-rec-gguf-f32')
$all = $timed + $other
python "$dir/run.py" @ab artifacts/lines @timed
python "$dir/run.py" @ab artifacts/recheck pp-ocrv6-small-rec-safetensors --sessions 4
python "$dir/run.py" @ab artifacts/extra @other --rounds 1 --sessions 1
python "$dir/run.py" @ab artifacts/check @all --mode check --rounds 1 --sessions 1
python "$dir/run.py" @ab artifacts/pages @main --mode pages --rounds 1 --sessions 1
python "$dir/report.py" artifacts/lines artifacts/recheck artifacts/extra artifacts/check artifacts/pages
~~~

rows.tsv 的 SHA-256 为 99cf28b03f8a98e28ee60325bc18201d926da18e04c5b4032ba10eeb5a96fe1b。每行依次存 ID、宽、高、参考文本和 RGB 文件 SHA-256，制表符分隔。程序验证模型入口和每个 RGB 文件的摘要。Tiny 的三份直接加载权重、V5 Safetensors 均已和 G:/models/maomi-bench/_runtime-cache/catalog-linux-4c8g 下的 alt-v6、alt-gguf、alt-v5 逐文件核对。模型、图像与输出原文保留在本机。

Release 构建 V5/V6 的 net8.0 至 net11.0 均通过。Runtime.Tests 默认和 DOTNET_EnableAVX2=0 各通过 ocr-kernels 36 项、ocr-input 6 项、tensor-transforms 24 项。V4 FP32 Consumer 使用本地 v4.gguf 和 tests/fixtures/real-models/ocr 验证 12 行和 265000 个 logits。未做 ARM 或 NativeAOT 性能测试。
