# OCR 模型 CPU 量化工具

本目录处理 [OmniDocBench v1.6_full](https://github.com/opendatalab/OmniDocBench#end-to-end-evaluation) 2026-12-07 榜单前十中选定的六个识别模型。只收录上游标注 Apache 2.0 且本次核查未发现额外商业限制的权重。模型、视觉编码器、来源提交和 SHA-256 记录在 [gguf.json](gguf.json)。

| 排名 | 模型 | 语言矩阵 | 视觉矩阵 | 输入 |
|---:|---|---|---|---|
| 1 | PaddleOCR-VL-1.8 | Q4_K_M | Q8_0 | PaddlePaddle BF16 |
| 3 | Sangfor-OCR | Q4_K_M | Q8_0 | 上游 Safetensors 转 F16 |
| 7 | OvisOCR3 | Q4_K_M | Q8_0 | mradermacher F16 |
| 8 | OvisOCR2 | Q4_K_M | Q8_0 | bartowski BF16 |
| 9 | MiniCPM-OCR-1.0 | Q4_K_M | Q8_0 | openbmb F16 |
| 10 | PaddleOCR-VL-1.6 | Q5_K_M | Q8_0 | PaddlePaddle BF16 |

混合精度量化保持张量名称、形状和元素数量。llama-quantize 会根据张量形状保留部分 F16、F32 或其他量化类型，清单记录实际分布。压缩比例按两个 GGUF 的总字节数计算。没有重新训练、删层或接入 C# Runtime。

## 运行已发布模型

下载 [llama.cpp b13304](https://github.com/ggml-org/llama.cpp/releases/tag/b13304) 的 CPU 构建，把 llama-server 和 llama-quantize 所在目录加入 PATH，或分别通过 --server、--quantizer 指定路径。以下命令使用 Python 3.12，在本目录执行。建议单独建虚拟环境。

```powershell
python -m pip install Pillow huggingface_hub
hf download whuanle/Maomi-OCR-CPU --include "OvisOCR3/*" LICENSE --local-dir models
python -X utf8 run_cpu.py models/OvisOCR3 crop.png another.jpg --threads 8
```

传入已裁好的文字图片。工具先校验模型目录下 manifest.json 中的两份权重，再启动仅监听本机的 CPU 服务，按顺序处理图片并退出。输出为每张图一行 JSON。finish 为 length 时，文本可能截断，可调整 --max-tokens。延迟 ms 不含进程启动和加载时间。完整文档流程需要额外的版面检测、排序和拼接。

## 从源文件量化

```powershell
python -m pip install gguf==0.19.0
python quantize.py PaddleOCR-VL-1.8 --download --source models/source --output models/paddle18
python -X utf8 run_cpu.py models/paddle18 crop.png
```

已有两份 GGUF 时省略 --download。可选 --text Q5_K_M 或 --vision Q4_0 做对照。输出使用新目录，任一输入摘要错误、量化失败或张量结构变化时不会发布半套文件。复现已发布版本时使用目录中的默认精度。PaddleOCR-VL-1.6 默认使用 Q5_K_M，因为 Q4_K_M 在小样本上少匹配了一张图。

### Sangfor-OCR

从 [ModelScope](https://modelscope.cn/models/zzxxhh0908/Sangfor-OCR/files) 下载 weights 目录。使用 [llama.cpp b13304 源码](https://github.com/ggml-org/llama.cpp/tree/b13304) 的转换脚本和配套 gguf-py。测试环境使用 CPU PyTorch 2.6.0、Transformers 4.57.6、huggingface_hub 0.36.2。原始 model.safetensors 的 SHA-256 应为 01dcb5addfa1d6133fd0930e79fa2484817cb0228af21cb4917fa73d04fa3147。

```powershell
New-Item -ItemType Directory -Force models/source
python ../llama.cpp/convert_hf_to_gguf.py weights --model-name Sangfor-OCR --outtype f16 --outfile models/source/Sangfor-OCR-F16.gguf
python ../llama.cpp/convert_hf_to_gguf.py weights --model-name Sangfor-OCR --outtype f16 --mmproj --outfile models/source/mmproj-Sangfor-OCR-F16.gguf
python quantize.py Sangfor-OCR --source models/source --output models/sangfor
```

输入目录只使用原版模型文件、词表和配置，不加入其他模型卡或自定义模板。不同版本的转换器可能修改元数据，导致哈希不同。分发时保留 [Sangfor 上游 NOTICE](https://github.com/sg56442/Sangfor-OCR/blob/main/NOTICE)、许可证、修改说明和两份配套文件。

## 对照验证

```powershell
python regions.py --download --dataset models/omni --output models/crops
python -X utf8 evaluate.py --cases models/crops/cases.json --model models/source/PaddleOCR-VL-1.8-GGUF.gguf --mmproj models/source/PaddleOCR-VL-1.8-GGUF-mmproj.gguf --output models/original.json
python -X utf8 evaluate.py --cases models/crops/cases.json --model models/paddle18/PaddleOCR-VL-1.8-Q4_K_M.gguf --mmproj models/paddle18/mmproj-PaddleOCR-VL-1.8-Q8_0.gguf --output models/quantized.json
python -m unittest -q
```

[regions.json](regions.json) 固定了 15 张不同文档的文字区块和原图摘要。标注来自 [OmniDocBench 数据集](https://huggingface.co/datasets/opendatalab/OmniDocBench/tree/aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec)，按多边形外接矩形向外扩两像素。其他模型使用 gguf.json 中相应的 --prompt，或用 --font 指定中英文字体进行合成样本冒烟测试。自定义 --cases 接受 JSON 数组，每项含相对路径 image、参考文字 text 和可选的 sha256。

统计移除空白后的完全匹配数和总编辑距离除以总参考字符数，保留标点、大小写和标注里的格式字符。样本用于参数选择和回归检查，不能推断整页、表格、公式能力或 OmniDocBench 官方得分。测量时应记录线程数、硬件和服务版本，并在相同负载下复测。

## 低功耗 x86 设备

以下两个配置都从 OvisOCR3 的原始 F16 文件独立量化。每次只部署所选版本的一对权重，保留清单和许可证。使用本目录里的 Python 3.12 脚本、gguf、Pillow、huggingface_hub、llama.cpp b13304 CPU 程序和 .NET 10。将 llama-server 和 llama-quantize 加入 PATH。

| 导出参数 | 语言矩阵 | 词嵌入 | 视觉矩阵 | 总大小 |
| --- | --- | --- | --- | ---: |
| --edge compact | Q3_K_S | Q3_K | Q4_0 | 400.8 MB |
| --edge balanced | Q3_K_M | Q4_0 | Q4_0 | 465.5 MB |

```powershell
python -m pip install gguf Pillow huggingface_hub
python quantize.py OvisOCR3 --download --source models/source --edge balanced --output models/balanced
python -X utf8 run_cpu.py models/balanced crop.png
python -X utf8 edge_cpu.py --vision models/balanced --task page agenda.png
```

### 短字段与整页混合输入

在 Maomi.LLM 源码树中，从本目录编译行识别程序。将 Tiny F16 的 GGUF 文件路径传给 --line-model。下面的命令在一批内复用行识别会话，按输入顺序输出 JSON。只有选择视觉路径时才读取视觉权重。例子使用 PowerShell。

```powershell
dotnet publish ../../Maomi.LLM.Ocr.Edge -c Release -o models/line
hf download cstr/PP-OCRv6_tiny_rec-GGUF --revision 048985e2a4d59ba3cb3387c7b6580a6e8d11886d --include "*f16.gguf" --local-dir models/tiny
$weight = (Get-ChildItem models/tiny/*.gguf).FullName
python -X utf8 edge_cpu.py --line-dll models/line/Maomi.LLM.Ocr.Edge.dll --line-model $weight --vision models/balanced field.png paragraph.png agenda.png
```

- 自动模式使用图片宽高和深色像素行分布做初筛。窄幅单行先走 Maomi.LLM，空结果或平均置信度低于 0.85 时转视觉识别。0.85 是可调的初始值，不能当作正确概率。若输入大小或背景变化大，请按业务类型指定任务。
- --task line 强制用行识别，宽高比最多为 320/48。--task region 读取普通文字，使用 512 上下文，最多生成 96 tokens。--task page 让视觉模型生成 Markdown、HTML 表格或 LaTeX，使用 2048 上下文，最多生成 512 tokens。已知的表格或公式裁图请指定 page。长页请先分区，finish 为 length 时须检查截断。
- 视觉路径默认 2 线程。每种视觉任务使用独立的本机服务，按组启动并退出。ms 只记录单次模型调用或 HTTP 请求，未计入 Python 预处理、临时 PNG 写入、校验、启动和重新加载。仅本机可信输入使用。输出 HTML 需要清洗后再渲染。
- 均衡版和紧凑版都使用完整参数量。混合精度 GGUF 的实际矩阵分布见 manifest.json。使用 run_cpu.py 读取这两种清单时自动选择短文本设置，不建议沿用旧版默认的 4096 上下文。

## OvisOCR3 结构化剪枝和逐层蒸馏

Slim 是中英文文字区域实验版。它保留 24 个语言层和原视觉编码器，裁剪共享输入和输出词表，并缩窄每层的前馈网络。表格、公式、整页仍用均衡版。两套语言权重的词元编号不同，请分别加载各自的 GGUF，沿用文件内的分词器。

### 复现导出

在本目录使用 Python 3.12、CPU 版 PyTorch 2.6、NumPy、gguf 和 Pillow。下例假设已按上文下载原始 OvisOCR3 F16 文件到 models/source，llama.cpp b13304 的 Windows CPU 二进制文件放在 models/llama。C++ 头文件需与二进制版本一致。以下命令使用 MinGW-w64 的 g++，在 PowerShell 中运行。

```powershell
git clone --depth 1 --branch b13304 https://github.com/ggml-org/llama.cpp.git models/headers
$inc = "models/headers"
$bin = "models/llama"
g++ -O2 -std=c++17 "-I$inc/include" "-I$inc/ggml/include" "-I$inc/tools/mtmd" capture_ffn.cpp "$bin/llama.dll" "$bin/ggml.dll" "$bin/ggml-base.dll" "$bin/mtmd.dll" -o "$bin/capture.exe"
python calibration.py models/train C:/Windows/Fonts/msyh.ttc C:/Windows/Fonts/simsun.ttc C:/Windows/Fonts/simhei.ttf
New-Item -ItemType Directory models/features
& "$bin/capture.exe" models/source/OvisOCR3.f16.gguf models/source/OvisOCR3.mmproj-f16.gguf models/train/calibration.tsv models/features
if ($LASTEXITCODE -ne 0) { throw "Feature extraction failed" }
python prune_ovis.py --source models/source --features models/features --width 2560 --output models/slim --quantizer "$bin/llama-quantize.exe"
python -X utf8 run_cpu.py models/slim crop.png --server "$bin/llama-server.exe"
python business_cases.py models/business C:/Windows/Fonts/msyh.ttc C:/Windows/Fonts/simhei.ttf
```

- calibration.py 生成 72 张合成图片和文字。capture_ffn.cpp 让 F16 教师模型同时读取图片与参考文字，记录每个前馈网络下投影的输入。此次每层有 9,236 行、3,584 列，24 个文件共约 3.18 GB，仅在导出阶段使用。路径和文件名建议使用 ASCII，校准 TSV 中的相对路径以执行目录为准。
- prune_ovis.py 只接受 gguf.json 锁定的 F16 文件。针对该分词器保留 95,213 个词元，包括特殊标记、单字符及其合并依赖，并重映射特殊标记编号。按激活和下投影列的平方范数乘积保留通道。用岭回归让学生的下投影拟合教师的输出，再量化为 Q3_K_M、词嵌入 Q4_0、视觉 Q4_0。此处仅做逐层蒸馏，未端到端训练。
- 宽度 3584 仅裁词表。2560 适合先做普通文字回归测试。--prune-only 跳过回归拟合，供同宽度对照。manifest.json 的 residual_mse_ratio 是校准特征上的输出均方误差相对直接删通道的比值。识别正确率需另行测量。
- business_cases.py 生成 15 张未参与拟合的测试图片。识别金额、设备号时应保留全角和半角符号差异，并检查字母 O 和数字 0。
- 导出操作要求新目录。对外分发前需随附原始许可证及修改说明。现有输出仅用于本机评测。

### 普通区域和整页分开部署

```powershell
python -X utf8 edge_cpu.py --line-dll models/line/Maomi.LLM.Ocr.Edge.dll --line-model $weight --vision models/slim --page-vision models/balanced --server models/llama/llama-server.exe field.png crop.png agenda.png
```

按顺序执行单行、普通区域和整页任务，每一组处理完退出相应进程。自动选择只检查尺寸和深色行分布。已知表格、公式或扫描页指定 --task page。仅部署 Slim 时只处理纯文字区域，缺少整页模型时对 page 报错。只希望保留一套视觉权重且必须处理整页时，选择均衡版即可。

### 300 MB 以内的文字区域权重

Slim2048S 和 Slim2560S 分别保留 2048 和 2560 个前馈通道。使用相同的 F16 教师特征，语言部分改用 Q3_K_S，共享词嵌入改用 Q3_K，视觉仍用 Q4_0。导出使用独立目录，避免和同宽度的其他精度混用。

```powershell
python prune_ovis.py --source models/source --features models/features --width 2048 --threads 3 --text Q3_K_S --embedding Q3_K --output models/slim2048s --quantizer models/llama/llama-quantize.exe
python prune_ovis.py --source models/source --features models/features --width 2560 --threads 6 --text Q3_K_S --embedding Q3_K --output models/slim2560s --quantizer models/llama/llama-quantize.exe
python business_cases.py models/stress C:/Windows/Fonts/msyh.ttc C:/Windows/Fonts/simsun.ttc --stress
```

两版权重分别为 277.8 MB 和 294.0 MB。小词表和低精度容易引起地名、单号错字。Slim 输出有时附带空的 `<think></think>` 前缀。仅在开头为空标签、有换行且后面有正文时，脚本会将去除前缀的结果放入 text，并以 raw_text 保留原始值。识别源代码或标记语言时应优先核对原始值。--stress 生成独立的 15 条业务文字，附加轻微旋转、缩放、模糊和 JPEG 压缩，不能代表真实扫描质量。
