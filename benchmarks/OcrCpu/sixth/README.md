# 第六轮 · 两套场景文字数据上的 CPU 对比

[实测解读](article.md) · [吞吐图](results/speed.svg) · [阶段图](results/stages.svg) · [框数分组图](results/density.svg) · [中位数](results/median.csv) · [逐轮数据](results/rounds.csv) · [输入清单](results/inventory.csv) · [权重与程序摘要](results/hashes.csv)

本轮只增加基准程序、分析和文档。产品仍用第五轮的独立 FP32 专包。所有命令在独立工作树根目录执行。结果位于 `G:/ocr-six`，不要在另一台机器上复用已有的计时目录。若只复算统计，可跳过下载、导出和推理。

## 选集依据

[OpenDataLab 在知乎列出的八套数据](https://zhuanlan.zhihu.com/p/547149447)涵盖多方向检测、中文字符、中文行、广告、招牌、街景、弯曲文字和合成字符串。下表标出它们适合回答的问题。本次只把其中两套计入正式结果。

| 数据 | 适用场景 | 本次选择 |
| --- | --- | --- |
| MSRA-TD500 | 多方向、多语言行检测 | 主要检验定位，无法单靠框标注复算转录 CER |
| CTW | 中文街景字符 | 字符到文本行需要额外聚合 |
| RCTW-17 | 中文自然图像，四边形行标注 | 测整图，另从带转录部分取行框 |
| ICPR MWI 2018 | 网图、广告、中英文排版 | 留作不同业务分布的扩展 |
| ShopSign | 店招、夜景、多视角 | 标注偏重招牌 |
| ICDAR2019-LSVT | 大规模街景精标注和弱标注 | 弱标注不能直接按全量检测真值使用 |
| Total-Text | 倾斜、弯曲和水平场景文字 | 用完整测试图，检查英文词级转录 |
| Caffe-ocr 中文合成数据 | 固定长度合成字符串 | 不含自然场景整图 |

- [RCTW-17 官方说明](https://rctw.vlrlab.net/dataset)、[论文](https://arxiv.org/abs/1708.09585)、[OpenDataLab 数据镜像](https://www.modelscope.cn/datasets/OpenDataLab/RCTW-17)。DSDL 的 4,229 条 test 记录不含实例。按原归档文件顺序及图像 SHA-256 去重，取前 120 张 test、前 220 张有标注的 train。未按模型结果挑选图片。前缀样本非随机，不代表整套官方测试，也无法排除预训练数据重叠。train 文件内标注单独计分。清单的 split=test 指进入本次计时，upstream 保存原划分。
- [Total-Text 官方项目](https://github.com/cs-chan/Total-Text-Dataset)、[镜像](https://www.modelscope.cn/datasets/Voxel51/Total-Text-Dataset)。使用版本 80d1d21080decfd7c99178a017de147220ce7525。测试图全部 300 张，缺标注的 img623、img621、img551 只计时。镜像的归一化坐标精度为 0.01。共 2,530 个区域，排除 410 个无转录、忽略或退化区域。预热 5 张训练图和 12 个训练裁剪。RCTW-17 使用上一轮独立 warm 的 5 张图和 10 个裁剪，不重复计分。
- RCTW-17 固化时大图等比缩放到长边至多 2,400 且不超过 400 万像素，缩小后按质量 95 存 JPEG。其行框从缩放后的 RGB、重新压缩前裁剪。Total-Text 的相同上限影响 30 张，标注框在固化后的解码像素上裁剪。两组裁剪均是水平外接矩形 PNG，含背景，不进行旋转纠正。每个引擎复用同一份输入字节。数据清单与源文件校验值保留在本机，不随代码分发图片、标注或识别文本。镜像不能代替原作者的许可，请按数据源说明使用。

## 复现环境

本次机器为 Windows 11、i5-13600KF、.NET 11。Python 3.12 使用 torch 2.6.0+cpu、onnx 1.17.0、numpy 1.26.4、Pillow 10.4.0、requests 和 psutil。OpenVINO 独立 Python 环境及 Windows x64 参考主机使用 2026.5.1。另需 VS 2026 C++ 工具。依赖第五轮工作树和 [reference](../reference/README.md) 已准备好的运行环境、模型、warm 输入与公共代码，详见 [第五轮](../fifth/README.md) 和 [LibTorch 桥](bridge/README.md)。

| 路径 | 用途 |
| --- | --- |
| `artifacts/ocr-cpu/f5addr/Runner.dll` | 第五轮最终裁剪、整图与导出 |
| `artifacts/ocr-cpu/f5addr-net/Runner.dll` | 专包全概率与检测图 |
| `artifacts/ocr-cpu/f5addrp/Runner.dll` | 插桩构建，仅单核分析使用 |
| `artifacts/ocr-cpu/reference/{host,host-src,venv}` | OV 公共宿主、对应源码和 Python 环境 |
| `artifacts/ocr-cpu/models/{det.onnx,v4.gguf}` | 检测 FP32 与转换后的识别 FP32 |
| `../maomi_llm/artifacts/model-research/ocr` | rec-static.onnx 和 ctc-characters.json |
| `../maomi_llm/artifacts/jevos-reference/llama` | llama.cpp b11239，66e665c42，Windows CPU |
| `../maomi_llm/artifacts/ocr-small/trials` | PaddleOCR-VL 1.8 的 lang.gguf、mmproj-Q8_0.gguf，脚本验证 SHA-256 |

在没有这些 Runner 构建的新副本中，分别使用 `python benchmarks/OcrCpu/build.py f5addr`、`python benchmarks/OcrCpu/build.py f5addr-net --kind v4net`、`python benchmarks/OcrCpu/build.py f5addrp --kind profile`。不要覆盖原始基准环境。运行下载脚本前为压缩分片、标注图片、FP32 张量和证据准备至少 20 GiB 空间。

```powershell
$b = 'benchmarks/OcrCpu/sixth'
python "$b/fetch_rctw.py"
python "$b/rctw.py"
python "$b/total.py" --download
python "$b/export_jit.py"
python "$b/bridge/build.py"
dotnet build "$b/LineHost" -c Release -f net11.0 -p:NuGetAudit=false -o G:/ocr-six/linehost
python "$b/line_reference.py"
python "$b/bench.py" prepare:rctw smoke:rctw proof:rctw tune:rctw
python "$b/bench.py" prepare:total proof:total page crop det rec labeled:rctw http
python "$b/profiles.py"
python "$b/http_more.py" compact
python "$b/extra.py"
```

计时串行，避免多进程争用同一组核心。命令按输出路径和配置复用成功的实验，若要重新计时请在新目录准备环境。每个命令完成再执行下一个，检查退出码和 run.log。单独复算如下。

```powershell
python "$b/test_scoring.py"
python "$b/report.py" numeric
python "$b/report.py"
python "$b/verify.py"
python "$b/width.py"
python "$b/routing.py"
python "$b/charts.py"
python "$b/finish.py"
```

## 计时和验收口径

1. 固定四个逻辑 CPU 2、4、6、8，按轮次种子 20261222 加轮号打乱。同轮相同输入 ID 和顺序。四个并发工作者，每次一个输入。前置调优按固定摘要选择 160 个裁剪、40 张图，试 1×4、2×2、4×1。与正式样本有交集，仅用于线程选择。主表以相同四流为基准。单独复测 OpenVINO 双流检测。三轮顺序依次为 Maomi、OpenVINO、PyTorch，下一轮将首个移至末尾。各指标独立取三轮中位数，low 和 high 是三轮吞吐最小值和最大值。
2. 整图和裁剪由 .NET 调用 C#、OpenVINO C API、LibTorch C++。PyTorch 按同一静态 ONNX 的初始化张量及算子构造原生模块，校验源文件哈希，使用 channels_last、trace、freeze 和 inference mode。模型前向没有调用 ONNX Runtime。LibTorch 拷贝结果到宿主缓冲的成本计入。Maomi 用 Top1 和专包内置解码，参考宿主输出全概率再做 CTC。端到端对照允许各自实现高效路径。
3. 纯网络另行验证完整输出。识别输出每个样本 265,000 个概率，检测输出 409,600 个概率。Maomi 写入调用方缓冲，OpenVINO 共享输出，PyTorch 保留自身的分配成本。后两者由 Python 驱动，含每次调用开销，不含导入和模型准备。概率落盘对照与正式计时分开。按类别 argmax 和像素 >0.2 比较，0.4 是连通区域均分门槛。进程峰值工作集含模型、框架、JIT 和预载图片或张量，不能当作模型权重大小。
4. 逐项复算所有裁剪的 CTC 字符 ID、文字和最大置信度差，逐图按输出顺序比较框坐标和文字。确认每个同源引擎三轮输出稳定。字符错误率为所有编辑次数除以总标注字符数。另报 NFKC、casefold、去空白后的统计。检测按水平外接矩形 IoU 降序贪心匹配，阈值 0.5，未匹配预测被单个忽略区覆盖至少一半时不计误报。精确定位和文字 F1 要求同一次匹配且原始文字完全相同。无公开转录的图只对比框和跨引擎文字，无法据此判断谁识别正确。
5. 跨模型使用相同 PNG 和相同 JSON 的本机 HTTP 单路串行请求，每次新建连接。请求体提前编码，计时包括网络往返、服务端解码和输出。每套按 SHA-256 排序取 40 个，另有两个预热样本。Maomi、OpenVINO、LibTorch 一次只处理一行，使用单线程识别。llama.cpp 为四线程单槽，CPU only，提示 `OCR:`，温度 0，生成上限 256，禁用提示缓存。仅模型和服务一起比较，不把两条路径的比值当成同权重框架加速。默认参数原始记录一轮，另有三轮带图像令牌参数的记录。检查实际 prompt_tokens，勿根据参数推算耗时。路由实验只混合已保存结果，未实现线上策略。
6. [层级分析](results/profile.csv)使用独立插桩构建，固定单个 CPU 2。检测表中的节点 234 是 64→16 的 3×3 卷积。识别节点 1 计时覆盖命中压紧分支的前 160 个节点，不能将其误当作单层深度卷积。全概率和裁剪模式工作量不同，禁止相减推算预处理开销。

`publish_local.py` 只把汇总和 SVG 同步到相邻中文站点工作树，不触发部署。归档使用 `archive.py`，只收集复现实验代码、汇总、去文本的逐条计时和 SHA-256 清单。它依赖现有项目源码及模型，不能单独部署为推理服务。
