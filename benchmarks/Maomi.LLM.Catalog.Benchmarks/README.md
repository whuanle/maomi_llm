# 模型目录 Linux CPU 评测

按模型 ID 启动独立的 .NET 10 进程。每次输出一条 JSON，进度写入 stderr。代码只调用 Maomi 的 C# 推理接口。评测时使用当前工作区的 Release 构建，发布目录保留运行时依赖，模型单独存放。

## 准备输入

从仓库根目录发布本项目，将发布结果和本目录的 `run.sh` 放到专用 Linux 虚拟机的同一目录。虚拟机配置为 4 个逻辑 CPU、8 GiB 内存，关闭 swap。评测时每个进程只加载一个模型，串行执行。2026 年 12 月 15 日使用 Alpine Linux 3.23.8 x86-64 和 .NET 10.0.15。

主表采用 Windows 11 专业版上的 Microsoft Hyper-V 第一代虚拟机，分配 4 个虚拟核心（每核 1 线程）和固定 8 GiB 内存，关闭处理器迁移兼容模式。系统盘为 SSD 上的 VHDX。运行前核对 Hyper-V 配置和 Linux 中的虚拟机厂商信息，确认 .NET 的 `Avx2.IsSupported` 和 `Fma.IsSupported` 均为真。在新结果目录中复测，以免跳过已有的 JSON。

- 模型按 Maomi.LLM.Models 的目录结构保存在 `models/<模型 ID>/` 下。下载时保留配置和分词器等配套文件。按 [catalog.json](../../src/Maomi.LLM.Models/catalog.json) 的 SHA-256 检查完整性。
- M2M100-418M 另放 maomi-m2m100-f32/model.safetensors 和同目录 config.json，OPUS-MT 另放 gguf/maomi-marian-en-zh-f32.gguf。路径均相对于各自的模型目录。
- 将 maomi_runtime/images 下的 line-0.png 到 line-5.png 和 agenda.png 放入 models/images。JEV 参考向量随评测程序输出。
- 在准备数据的机器上用 prepare_labels.py 从 models 目录生成五份字符表，脚本依赖 onnx 和 PyYAML。将生成的 JSON 文件放在评测程序集旁边。字符表的准备不计入推理。
- v5 Mobile、v6 Tiny 的 Safetensors 和 v6 Tiny 的两种 GGUF 通过模型 ID 下载，使用识别包内置的字典，计时输入与 ONNX 相同。另放的 alt-m2m、alt-opus 只检查加载兼容性。

## 测量

在发布目录设置 `MODEL_ID`，运行 `dotnet Maomi.LLM.Catalog.Benchmarks.dll` 即可测单个条目。批量复测时用 `sh run.sh` 传入各个模型 ID。该脚本会在每项前清理整个 Linux 客户机的页缓存，只适合独占的测试虚拟机。已完成的 JSON 会跳过，复测使用新的结果目录。

- load 是打开模型与建立可复用对象的墙钟毫秒数。ONNX 计算 LoadOnnx 和 CreateTop1Session 的耗时之和，不含字典读取、输入图片解码。其余模型使用各包默认加载入口。启动 CLR 不计时，首次 JIT 和延迟缺页会计入触发它们的阶段。
- firstMs 为首次单请求耗时。其后对同一输入重复至少 3 次且累计至少 1 秒，OXR 最少重复 1 次。以中位数 p50 反映复用延迟。wall 是整个复用窗口的毫秒数，cpuMs 是该窗口内本进程各线程 CPU 时间之和。cpuPercent 等于 100 × cpuMs / wall / 4。
- peakMiB 读取质量检查前的 /proc/self/status 的 VmHWM，涵盖进程启动、加载、首次调用及复用阶段，包括驻留的映射页。未包含另跑的质量样本。每行 JSON 同时保存测量次数、最小值、最大值和均值。
- 质量测试使用固定小样本。检索时各语言独立计算余弦相似度，唯一第一名才计为命中。返回数组中 -1 表示未命中。翻译及整页识别保留原始输出供核对。对照模型的加载错误只记原因，不计耗时或得分。各任务不共用评分尺度。

## 核对输出

逐项结果位于 `results/<模型 ID>.json`。行识别和分类逐条比较 `actual` 与 `expected`，保留原有空格。JEV 只核对参考序列中的状态、logits 和分数。OXR 对首次输出去除空白后，检查 3 组时间、主题和地点，共 9 个字段。英译中逐句检查 TCP 和端口、禁止删除备份、上午 9 点、两本书与 25 美元。四句独立计分，缺失指定信息时该句计 0 分。
