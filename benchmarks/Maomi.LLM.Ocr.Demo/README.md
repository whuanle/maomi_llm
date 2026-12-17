# Maomi OCR Demo

默认用 .NET 11 SDK 构建和运行。验证旧版运行时兼容性时，可在构建或发布命令中指定 `-p:MaomiAppFramework=net10.0`，也支持 `net8.0` 和 `net9.0`。Demo 通过公开会话加载固定权重，直接处理仓库的 RGB24 像素。无需 Python 推理环境。批测和报告使用 Python 3.8+ 标准库。以下命令从仓库根目录运行。

## 先识别六行

```powershell
$demo = 'benchmarks/Maomi.LLM.Ocr.Demo'
$work = 'artifacts/ocr-demo-rerun'
$models = 'G:/models/maomi-bench'
dotnet publish $demo -c Release --no-self-contained -p:UseAppHost=false -o "$work/bundle/app" --artifacts-path "$work/build"
dotnet "$work/bundle/app/Maomi.LLM.Ocr.Demo.dll" v5 "$models/pp-ocrv5-mobile-rec-onnx/model-f32.gguf" tests/fixtures/real-models/ocr auto 1 1 "$work/example.json"
```

参数依次为模型、权重路径、含 manifest.json 的样本目录、CPU 模式（auto 或 scalar）、会话数（1 或 2）、轮数（1 到 100）、输出 JSON。每次会在终端打印首轮预测和计时。输入和权重均校验摘要。要接入自己的像素，可以参考 [Recognition.cs](Recognition.cs) 的会话创建与提交逻辑，用自己的 ImageView 替换固定测试图。

| 模型 | 本次权重来源 | 任务 |
| --- | --- | --- |
| v3-en | pp-ocrv3-rec-en/model-f32.gguf | 英文行识别 |
| v3-zh | pp-ocrv3-rec-zh/model-f32.gguf | 中文行识别 |
| v4 | 仓库 artifacts/models/gguf/rec-f32.gguf | 行识别 |
| v5 | pp-ocrv5-mobile-rec-onnx/model-f32.gguf | Mobile 行识别 |
| oxr | oxr-1.0/model.safetensors 及同目录配套文件 | WholePage，固定 1 会话 1 轮 |

## OXR 分段计时

OXR 固定使用一个会话、一轮。可在 JSON 路径后追加 CPU 并发配额，默认值为 1。记录中的 `CpuPermits` 和 `PeakCompute` 分别表示配额和实际同时占用的峰值。

```powershell
dotnet "$work/bundle/app/Maomi.LLM.Ocr.Demo.dll" oxr "$models/oxr-1.0/model.safetensors" tests/fixtures/real-models/ocr auto 1 1 "$work/oxr-4.json" 4
```

`Samples[].Output.Stages` 记录首个 logits 前的五段耗时。各段相加为 `FirstLogitsMs`。`ToPatchesMs` 包含快照、排队和图像预处理，`VisionMs` 计至最后一层视觉编码输出，`VisualHeadMs` 计至视觉概率分布，`VisualEmbeddingMs` 包括视觉向量计算和多模态提示拼接，`PrefillMs` 计至首次输出 logits。整页耗时还包括后续生成与会话重置。

## 复现实验

```powershell
python "$demo/suite.py" "$work/bundle" --prepare $models --v4 artifacts/models/gguf/rec-f32.gguf
python "$demo/suite.py" "$work/bundle" --run "$work/local"
python -B "$demo/report.py" "$work/report" --local "$work/local"
```

准备阶段复制约 3 GiB 到工作目录。每次 `--run` 使用新目录，串行运行 13 个独立进程。Paddle 每组先跑一次首请求，再逐个会话各预热一次，最后计时四轮共 24 次。OXR 两页分别记录，包含第一次请求。原始记录区分 Startup 和 Samples。CPU 模式是调度选择，哪些算子使用向量指令由模型包决定。更多细节见 [包边界图](../../docs/models/ocr-family-modules.md)。

本地报告核对后，将 bundle 复制到有 .NET 11 运行时和 Python 的目标机，在 bundle 的父目录执行下面的命令。可以用 `--dotnet` 指定私有运行时的可执行文件。

```sh
python3 bundle/suite.py bundle --run server
```

将 server 目录拷回本地 `$work/server`。以下命令检查每个程序集和运行配置文件的 SHA-256、模型和输入身份、测量数量、输出一致性和关闭后的资源计数，再生成双机报告。

```powershell
python -B "$demo/report.py" "$work/report" --local "$work/local" --server "$work/server"
```

从已有报告的 JSON 重建图表只需仓库中的测试图和 Python。例如 `python -B benchmarks/Maomi.LLM.Ocr.Demo/report.py artifacts/replay --replay docs/benchmarks/ocr-20261212/local.json`。HTML 内嵌样本和样式，可单独离线打开。查看原始记录时请保留同名 JSON。
本次还单独做了一次 V4 倒序复测，原因是原测的单会话耗时在同一进程内发生明显变化。用同一份 bundle 在完整批测结束后执行以下命令，保留两组数据。

```powershell
python "$demo/suite.py" "$work/bundle" --recheck-v4 "$work/recheck"
python -B "$demo/report.py" "$work/report" --local "$work/local" --recheck-v4 "$work/recheck"
```

生成双机报告时也可加上 `--recheck-v4 "$work/recheck"`。复测仅用于检查本地波动。
