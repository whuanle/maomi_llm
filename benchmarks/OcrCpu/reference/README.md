# OCR 参考实现与逐项核验

在 Windows 11、i5-13600KF 的逻辑 CPU 2、4、6、8 上，OpenVINO 的 PP-OCRv6 Tiny 检测网络吞吐中位数为 121.73 张/秒，PP-OCRv4 识别网络为 341.08 行/秒。计时从内存中的 FP32 张量到完整概率输出，图片解码、预处理、CTC 和落盘由其他实验测量。三轮分别使用 100 张检测图片和 1,000 个文字行。每轮同一任务的三个引擎使用同序、逐项 SHA-256 一致的输入。

| 任务 | 引擎 | 并行请求 × 算子线程 × 批量 | 成功吞吐/秒 | P95 毫秒 | 每张或每行 CPU 毫秒 |
|---|---|---|---:|---:|---:|
| 检测 | ONNX Runtime 1.32.0 | 2 × 2 × 1 | 93.11 | 22.96 | 42.66 |
| 检测 | OpenVINO 2026.5.1 | 1 × 4 × 1 | 121.73 | 9.71 | 31.41 |
| 检测 | Paddle Inference 3.2.2 | 4 × 1 × 1 | 33.70 | 124.92 | 116.09 |
| 识别 | ONNX Runtime 1.32.0 | 4 × 1 × 1 | 234.07 | 17.69 | 16.86 |
| 识别 | OpenVINO 2026.5.1 | 4 × 1 × 1 | 341.08 | 11.95 | 11.64 |
| 识别 | Paddle Inference 2.6.2 | 1 × 4 × 8 | 163.15 | 53.10 | 24.34 |

[各轮与调优原值](reference-runs.csv)包含线程组合、模型首次调用、Python 模块导入加模型加载、峰值工作集等。正式结果各列独立取三轮中位数。P95 统计提交给引擎之后的单次运行，合批的各行记录整个批次的耗时，预先组批，不含在线合批等待。工作集包含预加载的全部输入、Python 和引擎。Windows CPU 时间分辨率约为 15.625 毫秒，短测的核心占用可能超出物理预算。

## 线程与权重

调优集使用不同的 10 张图片、95 个文字行，扫描 1 × 4、2 × 2 和 4 × 1。Paddle 另测批量 4、8。使用吞吐最高的已测组合进入留出集。OpenVINO 的两种检测配置调优差距只有约 3%，更换设备或负载应重新调优。

- [ORT 线程管理](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)采用顺序图调度、全部图优化、CPUExecutionProvider。单算子线程时共享一个会话，多线程时每个工作线程独立会话。计时使用每个工作线程独占的 I/O Binding，按形状复用输出。
- [OpenVINO CPU 调度](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device/performance-hint-and-thread-scheduling.html)固定 FP32 和张量形状，显式控制流数与线程总数，每个工作线程独占一个 InferRequest。关闭额外绑核，继承进程亲和性。
- [PaddleOCR 模型库](https://www.paddleocr.ai/v2.9.1/ppocr/model_list.html)公开推理参数使用 Paddle Inference CPU 与 oneDNN。每个工作线程持有 Predictor 或其克隆。3.3.1 在此 Windows 环境中对 V4 旧格式报 Filter 缺失，对 V6 报 PIR DoubleAttribute 不支持。改用上表中可启用 oneDNN 的版本。该对照覆盖原始网络及 Paddle 输入输出复制，未测 PaddleOCR 整套流水线。

V4 静态识别图的 SHA-256 为 e0fc7a260267ff8c1ed9cd7f77410d3fcafee6bc10c132bfb8ba00451e6c06ec，与 rec-f32.gguf 的 source_sha256 一致。原始动态 ONNX 由 onnxsim 0.8.1 固定 x 为 1×3×48×320，输出 1×40×6625。[参数核验](audit.py)重演 6 组 BatchNorm 折叠和 28 组通道缩放，Paddle 234 个原始参数对应的 188 个学习张量逐位一致。V6 检测网络使用目录中的 pp-ocrv6-tiny-det-onnx，输入 1×3×640×640。Paddle 原始参数与 ONNX 比对 162 个张量，159 个逐位一致，其余 3 个共 65 个非正规值在转换时归零，最大绝对差 9.62×10⁻³⁹。检测严格同文件对照采用 ORT 和 OpenVINO。

## 数值轮

[逐项记录](numerics.csv)是独立的调优集数值轮，每项附输入及输出摘要、最大误差位置、参考值和实测值。计时使用 --reuse 丢弃结果，数值轮保留整张概率图并使用 --dump。C# 的网络输出也单独落盘。复算拒绝缺少配对、输入次序不符或非有限值。

- 95 个文字行的 25,175,000 个概率分量，C# 基线和优化后的 95 份输出 SHA-256 全部一致。相对 ORT 的单分量最大绝对误差为 9.4831×10⁻⁵，平均置信度的最大绝对误差为 4.9472×10⁻⁶。C#、OpenVINO 和 Paddle 的 3,800 步 argmax、CTC 字符 ID 和文本与 ORT 一致。
- 10 张检测图的 4,096,000 个分数，C#、OpenVINO、Paddle 相对 ORT 的最大绝对误差分别为 0.0004913、0.0006444、0.0006109。按严格大于 0.2 二值化，C# 与 OpenVINO 各有一个分量跨阈值，都位于 X00016469671，Paddle 无变化。检测框精度另需按整页输出和人工框核验。

## 从隔离工作树根目录复算

使用 PowerShell 7。需要已保存的 base 目录、V4 的 rec-static.onnx 和同目录下的 ctc-characters.json、已导出的张量清单及原始权重。以下命令在新环境中执行。已有结果会由上层调度器跳过。

```powershell
$b='benchmarks/OcrCpu/reference'
$d='artifacts/ocr-cpu/reference'
$r='../maomi_llm/artifacts/model-research/ocr/rec-static.onnx'
$t='artifacts/ocr-cpu/models/det.onnx'
foreach ($name in 'venv','paddle26','paddle32') { uv venv --python 3.12 "$d/$name" }
$p="$d/venv/Scripts/python.exe"
$rec="$d/paddle26/Scripts/python.exe"
$det="$d/paddle32/Scripts/python.exe"
uv pip install --python $p numpy==2.5.5 onnx==1.24.0 onnxruntime==1.32.0 openvino==2026.5.1 psutil==7.2.2
uv pip install --python $rec numpy==1.26.4 paddlepaddle==2.6.2 psutil==7.2.2 setuptools==80.10.2
uv pip install --python $det numpy==1.26.4 paddlepaddle==3.2.2 psutil==7.2.2 setuptools==80.10.2
python "$b/fetch.py"
& $rec "$b/audit.py" rec
& $det "$b/audit.py" det
& $p "$b/audit.py" rec --onnx $r
& $p "$b/audit.py" det --onnx $t
python benchmarks/OcrCpu/run.py tune-ref
python benchmarks/OcrCpu/reference_matrix.py
# 另完成 matrix.py 的 base、compact 数值轮后
& $p "$b/score.py"
```

## 相同 RGB、裁剪和整页的 .NET 宿主

[独立宿主构建](build_host.py)从原 Runner 生成相同的计时、读图、裁剪与结果记录代码，直接提取 V6 Detect 和 Extract，并编译现有 CTC、ImagePreprocessor 和 LineFit。仅将网络调用转交给 [ORT](Engines.cs) 或 [OpenVINO C API](OpenVino.cs)，复用每个工作线程的固定缓冲区。宿主单独使用 .NET 11、Windows x64 和本地 wheel 的 DLL。sources.json 记录所用源文件和原生库摘要。多线程 ORT 池禁用空转，防止未使用的检测池抢占识别时间。

```powershell
python "$b/build_host.py"
$env:DOTNET_TieredCompilation='0'
$env:DOTNET_ReadyToRun='0'
$env:DOTNET_PROCESSOR_COUNT='4'
$old=(Get-Process -Id $PID).ProcessorAffinity
try {
    (Get-Process -Id $PID).ProcessorAffinity = 0x154
    foreach ($engine in 'ort','ov') {
        dotnet "$d/host/Host.dll" page artifacts/ocr-cpu/data/pages-r0.jsonl test "$d/demo-page-$engine" $r $t 4 1 $engine
    }
} finally { (Get-Process -Id $PID).ProcessorAffinity = $old }
```

page 从文件读取到所有文本框和识别结果，pixels 从预解码页面到检测框，crop 从预解码裁剪图到文字，line 从编码行文件到文字。后两项传 lines-r0.jsonl。固定相同的四个性能核后轮流运行各引擎，使用相同的轮次清单。整页允许不同引擎的浮点结果造成检测框差异，比较前需核对逐页框数、坐标与识别内容。
