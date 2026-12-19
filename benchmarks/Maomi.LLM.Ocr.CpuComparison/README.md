# PP-OCR CPU 对照实验

这是 Windows x64 的独立基准，单独引用 SimdPaddleOCR 源码。没有加入主解决方案。生产运行库无需克隆外部项目。参见本机读数和限制（本地资料）。

## 准备

使用 .NET 11、PowerShell 7、带子模块的 SimdPaddleOCR 提交 `6c879aad45de8fcf870a65c9531d3bc7da72fb77`。单核固定逻辑 CPU 8，四路固定 4、6、8、10。其他机器先检查拓扑，同时更新 Program.cs 和 evaluate.py 的掩码。

## 原始 ONNX 从 RGB 到识别文字

模型包优化与最新结果（本地资料） · 查看上一轮单核延迟、四路吞吐、内存和识别质量对比（本地资料）。

单独运行下面的脚本即可对比两款原始 ONNX。复用已有 measurements 目录中的 `data`、`dict.txt` 和 `dict-v6.txt`。measurement 必须由 `prepare.py` 从固定 `CorpusDir` 复制生成。正式测量期间不读取 Simd checkout 的样图、测试图或字典。两引擎和同预处理对照组共用同一份 Release 程序。测试时避免同时运行其他重负载作业。

```powershell
$bench = 'benchmarks/Maomi.LLM.Ocr.CpuComparison'
$simd = '../SimdPaddleOCR'
$simdReference = '../SimdPaddleOCR-pinned-bin'
$v5 = (Get-Content artifacts/ocr-v5-simd-compare-20261212-01a269fb/modeldir.txt -Raw).Trim()
$v6 = 'artifacts/ocr-cpu-1212/assets/v6'
$inputs = 'artifacts/ocr-sequence/measurements'
$work = 'artifacts/onnx-rgb-replay'
$options = @{SimdRoot=$simd; SimdReferenceDir=$simdReference; V5=$v5; V6=$v6; Measurements=$inputs}
& "$bench/onnx_paired.ps1" @options -OutputPath "$work/pairs"
$nodeOptions = @{SimdRoot=$simd; SimdReferenceDir=$simdReference; V5=$v5; V6=$v6; Measurements=$inputs}
& "$bench/profile_nodes.ps1" @nodeOptions -OnnxPairs "$work/pairs" -OutputPath "$work/nodes"
```

`simd` 使用 PaddleOcrRecognizer，`onnx` 使用 Maomi 自有预处理、Top1 会话和 CtcDecoder，`aligned` 在 Maomi 推理前调用 Simd 的同一预处理函数。仅对照程序绑定外部仓库的内部方法。audit 逐行验证 Simd 两种布局的张量位级一致性，并记录两套预处理差异和输入哈希。必须使用固定的 Simd 源码版本。独立节点计时构建会在输出目录生成源码副本，保持参考仓库原样。

三组运行顺序遍历全部六种排列，单核和四路各重复六轮。结果目录中的 pairs.csv、summary.csv、quality.csv 和两份 predictions.csv 分别保存每轮数据、汇总、文本质量和预测。单行输入从内存中的原始 RGB24 开始，到输出文字和置信度结束。所有 176 行按清单顺序执行，外部工作线程按行号循环分配。计时区间排除预热、模型加载、语料文件读取和结果序列化。

`prepare.py` 不再生成图片，也不再读取 Simd checkout。它从固定 `CorpusDir` 复制 176 行已经批准的 RGB24 语料，先校验 `rows.tsv` 的整体 SHA-256，再逐行校验宽高、文件大小和像素 SHA-256。v5 字典从其固定导出元数据生成；v6 字典优先复制 `CorpusDir` 同级的 `dict-v6.txt`，否则从仓库已固定的 v6 字符清单物化，最终必须匹配约定哈希。结果根目录保存 `corpus-provenance.json`，后续阶段统一读取 measurement 内的语料和两份字典。

v5 参数指向既有 PP-OCRv5 Mobile 导出目录，需含 original.onnx、static-48x320.onnx、model-f32.gguf、export-manifest.json 和 upstream-inference.yml。v6 是已导出的独立模型目录，benchmark 只读取 `original.onnx` 和 `model-f32.gguf`，不从 Simd checkout 读取字典。导出工具版本为 onnx 1.23.2、onnxsim 0.8.1、numpy 2.5.4、gguf 0.19.0。可选的独立概率验证使用 onnxruntime 1.32.0。

## 从仓库根目录运行

```powershell
$simd = '../SimdPaddleOCR'
$corpus = 'artifacts/bench-final-20261218/ocr-fp32/data'
$v5 = (Get-Content artifacts/ocr-v5-simd-compare-20261212-01a269fb/modeldir.txt -Raw).Trim()
$v6 = 'artifacts/ocr-replay/assets/v6'
# 使用导出环境。若只跑速度对照，可省略 --reference-pins
python tools/model-export/export_ppocrv6_tiny.py --source "$simd/models" --output $v6 --reference-pins artifacts/ocr-inference-migration/20261209-multimodel-01a25922/assets/pp-ocrv3-rec-en/pins.json
# 切换至语料环境
./benchmarks/Maomi.LLM.Ocr.CpuComparison/run.ps1 -SimdRoot $simd -CorpusDir $corpus -V5 $v5 -V6 $v6 -OutputPath artifacts/ocr-replay/measurements
```

原有的 modeldir.txt 和参考 pins.json 是本机实验资产。换机器时直接指定 v5 目录。生成 v6 参考概率时需要既有共享输入夹具及其本地路径。每次导出、测量使用新目录。避免使用 Python 的 -O 模式，以保留断言。

基准脚本将各轮原始数据、逐行预测和汇总写入 v5、v6 子目录。单核模式交替两引擎顺序。四路模式轮换 Simd、Maomi 默认线程池和 Maomi 专用工作线程。最后两边各单核跑全部 176 行一次。汇总会校验不同轮次、并发方式和引擎内同一输入的文本与置信度。跨引擎差异保存在 predictions.csv 中。

## 可选的真实模型回归

```powershell
dotnet run -c Release --project tests/Maomi.LLM.Ocr.MultiModel.PublicConsumer -- --assets artifacts/ocr-replay/assets --only maomi.ppocrv6.tiny.rec.bench.f32.v1 --iterations 1 --report artifacts/ocr-replay/validation/v6.json
```

这一步检查 6 条固定文本的两种像素格式。将全部 40 × 6906 个概率与原始 ONNX 的独立结果比较，再核对无观察器路径与诊断路径的字符、ID、分数和置信度，并验证取消、超时、关闭和预算约束。

回归工具 `Maomi.LLM.Ocr.MultiModel.PublicConsumer` 支持用 `MAOMI_FP32=1` 请求加速。若同时设置 `MAOMI_DISABLE_FMA=1`，工具会显式禁用 FMA 并检查回退。此时日志首行应包含 `FMA=False FP32=False`。这两个环境变量只用于测试进程。


## 比较严格模式与 NHWC 加速模式

在完成上面的模型准备后，用两个新目录运行。这里用到的 `$simd`、`$v5`、`$v6` 分别是参考仓库和两个模型目录。脚本将策略记录到每轮 JSON。生产应用通过 `CpuKernelOptions` 配置，只有基准和回归工具读取 `MAOMI_FP32` 环境变量。

```powershell
$bench = 'benchmarks/Maomi.LLM.Ocr.CpuComparison'
$fast = 'artifacts/ocr-replay/fp32'
$strict = 'artifacts/ocr-replay/strict'
& "$bench/run.ps1" -SimdRoot $simd -CorpusDir $corpus -V5 $v5 -V6 $v6 -OutputPath $fast -Fp32
& "$bench/run.ps1" -SimdRoot $simd -CorpusDir $corpus -V5 $v5 -V6 $v6 -OutputPath $strict
python "$bench/verify_quality.py" --fast $fast --strict $strict --v5 $v5 --v6 $v6
```

最后一步独立运行原始 ONNX，逐行对比文本和平均置信度，保存 `reference.csv`。本机这一步使用 onnxruntime 1.20.1 和 OpenCV 4.11.0。独立参考验证应在计时结束后运行。打开 `-Fp32` 需要 AVX2 和 FMA，基准程序会拒绝硬件不支持的配置，避免把回退结果误报为加速结果。详见实测报告（本地资料）。

## 比较两版运行库

在两个版本分别运行 `run.ps1` 完成计时和汇总。使用相同模型、输入、亲和性与精度策略，分别传入先前和当前版本的输出目录。

```powershell
python "$bench/compare_runs.py" artifacts/ocr-nhwc/measurements artifacts/ocr-cpu-gap/measurements
python "$bench/compare_runs.py" artifacts/ocr-nhwc/strict artifacts/ocr-cpu-gap/strict
```

脚本比较 176 条单核输出的文字、分数和模型预留，另列出六行热测的 P50、全语料的 P50 与四路专用线程吞吐。文本变化会触发失败。置信度差异单独报告，便于按业务阈值复核。

## 定位 CPU 差距

在仓库根目录运行。先按上文完成 `run.ps1 -Fp32` 获得 `$fast`，保留其中的可执行文件与语料。两次测量按顺序执行。示例使用新的结果目录。

```powershell
$opts = @{ SimdRoot=$simd; SimdReferenceDir=$simdReference; V5=$v5; V6=$v6; Measurements=$fast }
$pairs = 'artifacts/ocr-replay/pairs'
$nodes = 'artifacts/ocr-replay/nodes'
& "$bench/paired.ps1" @opts -OutputPath $pairs
& "$bench/profile_nodes.ps1" @opts -OutputPath $nodes
python "$bench/summarize_nodes.py" $nodes $fast --maomi-only --pairs $pairs
```

`pairs.csv` 保存 32 次无插桩测量。配对与普通速度测试可传 `-SimdReferenceDir` 使用固定 commit、逐文件 SHA-256 校验过的预编译 DLL；这些计时不会改为源码构建。节点分析工具在输出目录生成带计时器的源码副本，通过 MSBuild 单独编译。传入 `-SimdReferenceDir` 时，工具自动调用 `profile_nodes.py --maomi-only`，只运行 Maomi/ONNX 节点剖析，并在 `unsupported.json` 明确标记 Simd 节点数据不支持；移除该参数才会同时插桩 Maomi 与干净 Simd 源码。每次请求都由独立进程执行且严格串行。计时器只支持单路、一次首次运行和四次预热，退出时保存 TSV。请使用报告中固定的 SimdPaddleOCR 及其子模块版本。若源文件中的插入位置不唯一，工具会停止。节点名称和融合分组只适用于这两个固定模型。不要把本机生成的第三方源码副本纳入版本库。

计时完成后可用 `DOTNET_JitDisasm` 与 `DOTNET_JitStdOutFile` 对未插桩程序单独取反汇编。关注 `PackedConvolution:Tile`、`Nhwc:TileAvxAcc`、`Nhwc:GStripAvx`、`CpuKernelDispatch:ErfGate`、`Avx2Convolution:Sequence40` 和严格模式的 `Avx2Convolution:Horizontal40*`。Simd 侧开关实验每次启动新进程，分别设置一个报告列出的环境变量为 1，基线不设置。参数为 `simd 1 6 8 4`，后续文件、模型、字典和语料参数与 `paired.ps1` 一致。

分组耗时、开关实验和指令分析（本地资料）

## 序列与激活复测

本轮报告（本地资料）使用 `validate.ps1` 完成 JIT、无 FMA、无 AVX2、两种精度和独立参考检查。将 `$assets` 指向多模型回归语料根目录，`$v6` 的父目录作为 v6 语料根目录。随后将 `$fast` 设为新输出下的 measurements，运行上节的 paired 和 profile_nodes 脚本。

```powershell
$root = 'artifacts/ocr-sequence-replay'
& "$bench/validate.ps1" -SimdRoot $simd -CorpusDir $corpus -V5 $v5 -V6 $v6 -MultiAssets $assets -OutputPath $root
$fast = "$root/measurements"
```

可用 `python benchmarks/Maomi.LLM.Ocr.CpuComparison/fit_erf.py` 单独复算向量 Erf 系数和误差网格。此离线实验另需 SciPy，本机为 1.15.1。运行库没有该依赖。
