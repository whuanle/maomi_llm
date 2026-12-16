# Maomi-OCR-CPU 双文件基准

在仓库根目录使用 .NET 10 和已下载的模型子目录。每组文件应包含发布时的 `manifest.json`、语言 GGUF、视觉 GGUF。模型仓库为 [Hugging Face](https://huggingface.co/whuanle/Maomi-OCR-CPU/tree/21198dca6f28548ff1a84f6d5f117d57e14d34c5) 和 [ModelScope](https://modelscope.cn/models/whuanle/Maomi-OCR-CPU)。仅使用可信来源的清单和权重。

```sh
dotnet publish benchmarks/Maomi.LLM.Ocr.Vision.Benchmarks -c Release -f net10.0 -o artifacts/vl-app
dotnet artifacts/vl-app/Maomi.LLM.Ocr.Vision.Benchmarks.dll models/OvisOCR3
```

第一行 JSON 为 Maomi.LLM 源码版的文件加载测试。仅在本基准中注册 ProbeAdapter，将元数据预算放宽到 256 MiB，受控内存上限为 2 GiB。依次调用 ModelLoader.Load，验证整个文件的 SHA-256，读取目录，检查张量范围与总元素数，映射并读取每个张量的首尾字节。每次释放一份权重再加载下一份。计时只覆盖 Load。另用空注册表实际调用 Load，记录返回的错误码。该探针不建立推理会话，不能用来判断 OCR 架构已获支持。峰值为进程在探针阶段结束时的历史驻留内存峰值。

## 可选的外部识别对照

安装 Pillow 和 huggingface_hub，准备 [llama.cpp b13304](https://github.com/ggml-org/llama.cpp/releases/tag/b13304) CPU 的 llama-server，最后一个参数填写可执行文件路径。

```sh
python tools/model-export/ocr_cpu/regions.py --download --dataset artifacts/omni --output artifacts/regions
dotnet artifacts/vl-app/Maomi.LLM.Ocr.Vision.Benchmarks.dll models/OvisOCR3 artifacts/regions /path/to/llama-server > ovis3.jsonl 2> ovis3.log
```

服务独立打开同一对 GGUF，使用 CPU 4 线程、单槽、上下文 4096，关闭提示缓存，种子 42，温度 0，输出上限 96 tokens。第二行记录子进程启动至健康检查成功的时间和提示词。随后 19 行依次为区域 0 的首次请求、同图复测 3 次、区域 0 至 14 各一次。计时从本机 HTTP 发送到收齐响应，图片已转成请求体。CPU 时间与峰值驻留内存属于服务进程。请单独保留标准错误日志。

复现报告时，每个模型启动三个新进程，前两次仅测加载，第三次加上外部对照。每次启动前仅在专用 Linux 虚拟机内清理客户机页缓存。先对每次两份文件的 loadMs 求和，再取三次中位数。仅用最后 15 行统计跨图中位数、累计耗时和字符错误率。使用 tools/model-export/ocr_cpu/evaluate.py 的 normalize 与 distance，先去空白，再用总编辑距离除以总参考字符数。完全匹配按编辑距离为零计。四核 CPU 占用率为 25 × CPU 毫秒合计 ÷ 请求毫秒合计。

## 低功耗对照参数

给带图像的命令增加第四个参数。standard 为默认对照，edge 与 edge4 分别使用 2 和 4 线程、512 上下文、16 至 128 个图像 token。page 使用 2 线程、2048 上下文、256 至 1024 个图像 token，page-standard 使用 4 线程和原服务设置。两种 page 模式各按 cases.json 顺序执行一次，每个样本最多生成 512 tokens，没有前置的 4 次短图请求。清单中每项包括 image 和 sha256。edge、edge4、page 的 batch 与 ubatch 都为 128，关闭 repack、缓存和轮询。
