# Maomi LLM Web

一个 ASP.NET Core 进程在 8080 端口托管 Blazor WebAssembly、模型下载器和 CPU 推理 API。模型文件和启用列表保存在同一个数据卷中。浏览器关闭后，下载和推理服务继续运行。

服务端的 JIT 和 Native AOT 发布、Blazor WebAssembly 客户端均使用 .NET 11。客户端单独发布，服务端的 RID 和 AOT 参数只用于服务端。

## 用 Docker 启动

在仓库根目录用 PowerShell 设置两个不同的随机密钥。将这两个值分别保存到密码管理器，后续重建容器时复用。

```powershell
$env:MAOMI_ADMIN_KEY = [Guid]::NewGuid().ToString('N')
$env:MAOMI_API_KEY = [Guid]::NewGuid().ToString('N')
docker compose up -d --build
```

如已发布到 Docker Hub，可直接使用同一个 [compose.yaml](../../compose.yaml) 拉取镜像。设置上面的两个服务密钥后，选择与服务器 CPU 匹配的标签。

```powershell
$dockerUser = Read-Host '发布镜像的 Docker Hub 用户名'
$env:MAOMI_IMAGE = "$dockerUser/maomi-llm:jit"
docker compose up -d --no-build --pull always
```

支持 AVX2 的 x64 服务器可以将 `jit` 换成 `aot-avx2`。生产环境建议固定版本，例如 `v1.2.3-jit` 或 `v1.2.3-aot-avx2`。切回本地构建或导入镜像时，先执行 `Remove-Item Env:MAOMI_IMAGE -ErrorAction SilentlyContinue`。

已有预构建的 Linux x64 镜像包时，在设置密钥后执行下面两条命令即可跳过编译。只需镜像包和仓库根目录的 [compose.yaml](../../compose.yaml)。

```powershell
docker load -i artifacts/maomi-llm-local.tar.gz
docker compose up -d --no-build
```

1. 打开 [控制台](http://localhost:8080/)，用 `MAOMI_ADMIN_KEY` 进入。PowerShell 中可用 `$env:MAOMI_ADMIN_KEY | Set-Clipboard` 复制。
2. 搜索 `bge-small-zh-v1.5`，点击「下载并启用」。需要预先缓存文件时选择「仅下载」。
3. 「已启用」表示已完成文件校验和模型加载。打开 [Scalar](http://localhost:8080/scalar/)，在 Bearer 认证框中填入 `MAOMI_API_KEY`，即可调用推理接口。也可导入 [OpenAPI JSON](http://localhost:8080/openapi/v1.json)。
4. 点击「停用」后新请求立即被拒绝，已有推理完成后释放会话并保留文件。重启只恢复已启用的模型。

默认端口绑定到本机。远程使用时建议通过 HTTPS 反向代理接入，限制管理路径的来源。需要直接绑定指定网卡时设置 `MAOMI_BIND`。页面、文档和 `/health` 可匿名读取。管理员密钥可管理和调用模型，独立的 API 密钥只可推理和列出已启用模型。未配置管理员密钥时服务拒绝启动。

## 文本嵌入的并发配置

`POST /v1/embeddings` 接收一条非空 `input`，最长 8,192 个 UTF-16 代码单元，返回 `model` 和完整的 `vector` 数组。服务按原文编码。需要检索指令时，由调用方按模型给查询或文档添加一次前缀，和建库时保持一致。

| 环境变量 | 默认值 | 作用 |
|---|---|---|
| `MAOMI_EMBEDDING_CPU` | 可用逻辑处理器数与 4 中较小的值 | 所有嵌入模型共享的计算线程上限，含辅助线程 |
| `MAOMI_EMBEDDING_WORKERS` | 1 | 同时执行的批数，取 1 至 CPU 额度。每批独占可变状态 |
| `MAOMI_EMBEDDING_LONG_WORKERS` | WORKERS | 长文在途达到此数且短句已排队时，允许短句获得更多执行机会。取 1 至 WORKERS，纯文档仍可用满全部名额 |
| `MAOMI_EMBEDDING_BERT_THREADS` | CPU 额度 | BGE、E5 small v2、GTE 的单批投影并行度上限，取 1 至 CPU 额度 |
| `MAOMI_EMBEDDING_BATCH` | 8 | BERT 系、MiniLM 及已启用合批的 JevEmbed 每批最多 1–8 条。设为 1 关闭动态合批 |
| `MAOMI_EMBEDDING_JEVEMBED_BATCH` | 0 | 设为 1 允许 JevEmbed 合并短问。按原始 UTF-8 字节数加 1 估算，每条至多 128、整批至多 512，空白也计入。超出单条阈值的输入独立执行。可先用每批 4 条、2 个工作线程、4 个 CPU 名额压测。该开关独立于 FP32 设置 |
| `MAOMI_EMBEDDING_BALANCE` | 1 | 多个执行名额时按队列长度限制每批条数，避免一批拿走所有短句。设为 0 恢复按原上限收集，单执行名额时无影响 |
| `MAOMI_EMBEDDING_QUEUE` | 32 | 全部嵌入模型合计等待名额，取 0–4096。设为 0 时执行名额满即拒绝 |
| `MAOMI_EMBEDDING_QUEUE_MS` | 5000 | 等待执行名额的期限，取 1–600000 毫秒 |
| `MAOMI_EMBEDDING_MEMORY_MIB` | 12288 | 共享受控预算，取 64–1048576 MiB。计入映射权重、工作区和等待载荷额度，实际工作集另测 |
| `MAOMI_EMBEDDING_PACKED` | 0 | 设为 1 允许 FP32 累加。BERT 系及 MiniLM 使用常驻投影面板。JevEmbed 在 AVX2/FMA 上启用向量化 SiLU、32 词元起的分组查询注意力与 128 词元起的分块下投影。Qwen3 还对末层以外的注意力输出和门投影分块。切换前验证检索和旧索引兼容性 |

短句仅与同一模型同一加载代次的已到达短句合批，没有额外等待窗口。长句在队首默认最多让行三个短批。例如 `WORKERS=4`、`LONG_WORKERS=2` 时，若已有至少两条长文占用执行名额且短句在等待，队首长文最多让行十二批。该长文等待达到排队期限的四分之一或 200 毫秒中较短者时，恢复三批规则，已经让行的批次继续计数。没有短句等待时立即调度长文。详见[混合队列回归](../../benchmarks/Embedding.Cpu/round3/web.md)。

停用时等待和正在执行的嵌入请求会收到取消信号，返回 409 或已经完成的结果。队满或执行预算不足返回 429 并附 `Retry-After: 1`，排队超时返回 504。一个用户断开不会取消仍有其他用户在等的批次。

空闲时直接向 Core 专用计算线程提交，JevEmbed 保持异步派发同步计算。Core 会话按模型加载实例和单条或批量输入类型复用，在整个进程的嵌入调度器内共享有界池。不同请求间不复用文本、向量或会话上下文。分批规则与测试见[第二轮 Web 调度](../../benchmarks/Embedding.Cpu/round2/web.md)。

`GET /admin/embeddings/capacity` 使用管理员密钥，返回计算与执行名额、排队、受控字节数和累计拒绝数。`X-Maomi-Queue-Ms`、`X-Maomi-Batch-Id`、`X-Maomi-Batch-Size`、`X-Maomi-Batch-Tokens`、`X-Maomi-Tokens`、`X-Maomi-Truncated` 分别报告服务器等待毫秒数、批号、批内条数、批内有效词元数、本条有效词元数、是否截断。详见[调度与回归](../../benchmarks/Embedding.Cpu/web.md)。

## 决策与分类的并发配置

`POST /v1/decisions` 的三个 JevOS 模型与 `POST /v1/classifications` 的 Verdict Small、Watt Flash 0.1 共用一个进程内队列和 CPU 调度器。每个请求使用独立会话。同一份只读模型权重可同时处理不同用户的输入。进程内使用 8 GiB 的受控内存预算，包含映射权重、模型常量和工作区。实际工作集还受文件页驻留和应用自身开销影响。

| 环境变量 | 默认值 | 作用 |
|---|---|---|
| `MAOMI_DECISION_CPU` | 可用逻辑处理器数减 1，限制在 1–4 | 同时参与决策计算的线程上限，含算子辅助线程。可配置为 1 至进程可用逻辑处理器数 |
| `MAOMI_DECISION_WORKERS` | 2，至多为 CPU 额度 | 同时执行的请求数，取值 1 至 CPU 额度 |
| `MAOMI_DECISION_QUEUE` | 16 | 两个接口合计可等待的请求数，范围 0–4096，设为 0 时繁忙即拒绝 |
| `MAOMI_DECISION_QUEUE_MS` | 5000 | 从申请执行名额起计算的最长排队时间，范围 1–600000 毫秒，开始推理后结束计时 |
| `MAOMI_DECISION_INT8` | 0 | 设为 1 时三个 JevOS 模型显式使用 INT8 激活，需要 AVX2、FMA、AVX-VNNI，概率可能改变 |
| `MAOMI_DECISION_PREPACK` | 0 | 使用 INT8 时设为 1，加载两个 Q8 模型时每个额外保存 472.5 MiB 的面板 |

例如，部署在有其他业务的主机时，可将以下变量传给 Web 进程或在运行 Compose 前设置。启用 INT8 前先用业务标签和阈值验证[概率偏差](../../benchmarks/Maomi.LLM.Decision.Latency/COMMUNITY-100-Q8-INT8.md)。

```powershell
$env:MAOMI_DECISION_CPU = '4'
$env:MAOMI_DECISION_WORKERS = '4'
$env:MAOMI_DECISION_QUEUE = '16'
$env:MAOMI_DECISION_QUEUE_MS = '5000'
$env:MAOMI_DECISION_INT8 = '1'
```

只有一个请求时，投影和注意力可借用空闲计算名额。多个请求同时执行时，它们共享同一上限。等待采用先进先出，出队后才创建推理会话并申请工作区。每个请求独立返回，完成顺序取决于计算量。队列按请求排序，单个调用方可以占用多个等待名额。多个 Web 副本各自拥有一套额度。进程总 CPU 还包括 HTTP、GC、模型加载和其他模型任务。需要整进程硬限制时，可为容器设置 CPU 配额。

队列满、超时或受控内存不足时返回 429 和 `Retry-After: 1`。客户端应受自身截止时间约束，至少等待指定秒数并加入随机延迟后再重试。客户端断开时取消排队或正在执行的任务。停用模型后等待中的请求返回 409，已取得租约的推理可以完成。响应头 `X-Maomi-Queue-Ms` 给出等待毫秒数。

使用管理员密钥查看当前容量和进程启动以来的统计。

```powershell
Invoke-RestMethod http://localhost:8080/admin/decisions/capacity -Headers @{ Authorization = "Bearer $env:MAOMI_ADMIN_KEY" }
```

`activeCompute / cpuLimit`、`running / workers` 和 `queued / queueLimit` 分别表示计算、请求和等待名额的使用情况。`peakCompute` 记录参与计算的峰值线程数。`rejected` 统计队列满或预算不足，`expired` 单独统计等候超时。持续积压时结合等待时间和每秒成功请求数调整容量，扩大队列只能缓冲短时突发。[五模型 HTTP 压测与复现步骤](../../benchmarks/Maomi.LLM.Decision.Latency/CONCURRENCY.md)

## 调用示例

```powershell
$headers = @{ Authorization = "Bearer $env:MAOMI_API_KEY" }
Invoke-RestMethod http://localhost:8080/v1/models -Headers $headers
$result = Invoke-RestMethod http://localhost:8080/v1/embeddings -Headers $headers `
    -Method Post -ContentType 'application/json; charset=utf-8' `
    -Body (@{ model = 'bge-small-zh-v1.5'; input = '猫咪智能助手' } | ConvertTo-Json)
$result.vector.Count  # 512
```

从镜像 `0.0.2-jit` 和 `0.0.2-aot-avx2` 起，启用 `qingyi-mt-140m` 即可使用 143.85 MB 的 INT8 模型做中英互译。请求使用 `en` 和 `zh`，每句最多 512 个输入词元，包含方向和结束标记。

```powershell
$body = @{ model = 'qingyi-mt-140m'; input = 'The server uses TCP port 8080.'; source = 'en'; target = 'zh' } | ConvertTo-Json
Invoke-RestMethod http://localhost:8080/v1/translations -Headers $headers -Method Post -ContentType application/json -Body $body
```

以下接口均接受 JSON。调用前在控制台启用相应模型。模型名称区分大小写，实际可用列表以 `GET /v1/models` 为准。

| POST 路径 | 示例模型 | 除 model 外的请求字段 | 返回字段 |
| --- | --- | --- | --- |
| /v1/embeddings | bge-small-zh-v1.5 | `input` | model、vector |
| /v1/translations | qingyi-mt-140m、small100、plamo-3-translate-0.8b、hy-mt3-1.8b、index-translate-2b | `input`、`source`、`target`，如 en 和 zh | text |
| /v1/classifications | verdict-small | `input`、`labels` 字符串数组 | label、confidence |
| /v1/decisions | jevos-v4 / jevos-v4-q4 / jevos-v5 | `evidence`、`question` | answer、yesProbability |
| /v1/vision/detect | 本地 YOLO 包目录名 | `image`，可选 `confidence`、`iou` | `boxes` 数组，元素含 x、y、width、height、classId、className、confidence |
| /v1/ocr/line | pp-ocrv6-tiny-rec-gguf-f16 | `image`，裁好的文字行 | text、confidence |
| /v1/ocr/detect | pp-ocrv6-tiny-det-onnx | `image`，正向页面 | 文字框数组，含 x、y、width、height、score |
| /v1/ocr/document | indra-ocr / pleias-ocr / pleias-ocr-extended | `image` | text、termination；Pleias 另返回 markdown、document |

JevOS 根据模型 ID 加载对应的量化包。`jevos-v4` 和 `jevos-v5` 分别使用 v4、v5 的 Q8_0 权重，`jevos-v4-q4` 使用 v4 的 Q4_K_M 权重。

```powershell
$body = @{ model = 'jevos-v4-q4'; evidence = 'The store is closed on Sundays.'; question = 'Is the store open on Sunday?' } | ConvertTo-Json
Invoke-RestMethod http://localhost:8080/v1/decisions -Headers $headers -Method Post -ContentType application/json -Body $body
```

JevOS 根据模型 ID 加载对应的量化包。`jevos-v4` 和 `jevos-v5` 分别使用 v4、v5 的 Q8_0 权重，`jevos-v4-q4` 使用 v4 的 Q4_K_M 权重。

```powershell
$body = @{ model = 'jevos-v4-q4'; evidence = 'The store is closed on Sundays.'; question = 'Is the store open on Sunday?' } | ConvertTo-Json
Invoke-RestMethod http://localhost:8080/v1/decisions -Headers $headers -Method Post -ContentType application/json -Body $body
```

检测也可以直接上传图片字节。模型 ID 放在查询参数中，认证和框数组响应沿用 JSON 接口。以下示例使用上面的 Bearer 请求头。

```powershell
Invoke-RestMethod 'http://localhost:8080/v1/ocr/detect/raw?model=pp-ocrv6-tiny-det-onnx' -Headers $headers -Method Post -ContentType image/jpeg -InFile .\page.jpg
```

请求体为单张图片，支持 `image/jpeg`、`image/png` 和 `application/octet-stream`。必须给出 Content-Length，允许 1 字节至 4 MiB。缺失长度返回 411，超过上限返回 413，类型不支持返回 415。上传与推理合计最多同时持有 16 份二进制请求缓冲，满时返回 429。推理仍受原有模型并发限制。请求体读取完毕后才进入模型队列。整图基准程序中的二进制识别路由只用于实验。

对 `pp-ocrv6-tiny-det-onnx`，可设置 `MAOMI_OCR_TINY_REUSE_RGB=1` 让每个检测会话按需保留一块 16 MiB RGB24 缓冲，默认值为 0。四会话合计最多保留 64 MiB，另计模型、工作区、原生解码和请求内存。只有同步检测期间使用图片，响应保存独立的框数据。停用模型后释放缓冲引用。该选项不改变其他检测、识别或整页接口。小负载场景可保留默认设置。

在「整页识别」下启用 [Indra OCR](../Maomi.LLM.Runtime.Ocr.Indra/README.md) 后，以上三个 OCR 接口都可使用 `model = 'indra-ocr'`。整页接口逐行返回以换行符分隔的纯文本，`termination` 为 `Completed`。输入应为正向横排图片。

### 翻译准入与合批

所有已启用的翻译模型共享一个先进先出队列和最多 4 个 CPU 许可。同一时间只调度一个翻译模型。QingYi 最多同时处理四组请求，SMALL-100 最多同时处理四个会话，两者的投影都可以借用当前模型的空闲 CPU。PLaMo、Hy-MT3、IndexTranslate 每次独占四核预算完成一次提交。队首是大模型时，后来的短句也会等候。卸载时旧请求返回 409，客户端断开时取消其等待。

| 配置 | 默认值 | 范围与作用 |
| --- | ---: | --- |
| `MAOMI_TRANSLATION_QUEUE` | 32 | 0 至 256 条等待请求，0 表示繁忙时立即拒绝 |
| `MAOMI_TRANSLATION_QUEUE_MS` | 30000 | 1 至 600000 毫秒，限制进入计算前的等待 |
| `MAOMI_TRANSLATION_BATCH` | 3 | 1 至 3 行，1 关闭自动合批 |
| `MAOMI_INDEX_TRANSLATE_CONTINUOUS` | 0 | 设为 1 并将合批上限设为 2 或 3，可为 `index-translate-2b` BF16 启用连续批处理 |

默认情况下，QingYi 最多合并两句，PLaMo、Hy-MT3、IndexTranslate 最多合并三句。调度器从队首提取同一加载实例、同语言对且相邻的请求。每条实际提示最多 192 个词元，合计最多 384 个，每个后续提示长度与首条之比在 1/2 至 2 之间。只取已经到达的请求。QingYi 最多有四个工作区同时计算，八句全开时共预留 404 MiB。批中已结束的行退出后续解码，整批完成时按各自请求返回。断开一行会结束该请求的等待，仍在计算的批次要到所有客户端都退出或模型卸载时才会整体取消。

SMALL-100 使用 `M2M100TranslationRuntime.FilteredAdapter`，在 4 GiB 受控预算内共享模型，每个会话独立处理一句并持有自己的缓存。支持 AVX-VNNI、AVX2 和 FMA 时，运行时用共享索引筛选候选词元，再用原始 FP32 权重计算候选分数。缺少 AVX-VNNI 时回退到批量词表投影，缺少 AVX2 或 FMA 时使用原始权重。

开启连续批处理后，IndexTranslate 在有空位时从共享队首拉取同一加载实例的请求，可混合翻译方向。每条提示独立受模型的 512 词元上限约束。短句先完成就先返回，单个客户端断开后在计算步骤之间释放该行。遇到其他模型时停止补位，等当前请求结束后再切换模型。将开关改回 0 并重启服务即可恢复默认行为。

连续模式下，`X-Maomi-Batch-Size` 记录本句参与解码的最大行数，仅预填充时为 1。`X-Maomi-Queue-Ms` 只计入共享队列的等待。运行库按实际提示长度和剩余生成预算预留 KV 空间，空间不足时已拉取的队首占用一个槽位，在当前窗口排空后执行。这段等待计入端到端延迟。

成功响应包含完整 `text`。默认模式下，`X-Maomi-Queue-Ms` 记录进入计算前的服务端等待毫秒数，`X-Maomi-Batch-Size` 记录该次提交的行数。两种模式队满均返回 429，排队超时返回 504，达到生成上限或译文为空返回 422。请按模型检查语言代码，超长输入分句后重试。Marian 和 M2M100-418M 的转换权重可通过对应 C# 类库直接加载。

### 图像输入

[Pleias-OCR](../Maomi.LLM.Runtime.Ocr.Pleias/README.md) 通过独立 `pleias-ocr` 子进程运行纯 CPU FP32 ONNX 模块，支持版面、阅读顺序、表格、公式和 Markdown。`pleias-ocr` 为 114.43 MiB 基础版，`pleias-ocr-extended` 为 218.32 MiB 扩展版。容器已固定安装 Python 运行时；在容器外运行 Web 时还需按 Pleias 包 README 安装官方 Python 包。

图片字段传 PNG 或 JPEG 字节的 Base64 字符串，去掉 data URI 前缀。编码前最多 4 MiB，宽高各不超过 4096，解码后的 RGB 最多 16 MiB。翻译语言代码随模型变化，例如 PLaMo 简体中文使用 `zh-hans`。

```powershell
$body = @{
    model = 'pp-ocrv6-tiny-rec-gguf-f16'
    image = [Convert]::ToBase64String([IO.File]::ReadAllBytes('line.png'))
} | ConvertTo-Json
Invoke-RestMethod http://localhost:8080/v1/ocr/line -Headers $headers -Method Post -ContentType application/json -Body $body
```

## 本地 YOLO 检测

YOLO 模型不进入模型清单、下载队列或管理端。启动服务前将 `MAOMI_YOLO_MODEL_DIR` 设置为单个导出包目录，或包含多个导出包的目录；服务只检查该目录本身及直接子目录，不递归扫描其他位置。每个包含 `meta.json` 的包目录名就是 API 使用的模型 ID。`labels.txt` 必须与 `meta.json` 中的类别名称一致，ONNX 文件必须通过元数据中的字节数和 SHA-256 校验。

```powershell
$env:MAOMI_YOLO_MODEL_DIR = 'C:\models\yolo'
$body = @{
    model = 'yolo11n'
    image = [Convert]::ToBase64String([IO.File]::ReadAllBytes('camera.jpg'))
    confidence = 0.25
    iou = 0.45
} | ConvertTo-Json
Invoke-RestMethod http://localhost:8080/v1/vision/detect -Headers $headers -Method Post `
    -ContentType application/json -Body $body
```

`confidence` 和 `iou` 可省略，默认分别为 0.25 和 0.45；两者都必须位于 `[0,1]`。成功响应为 `{ "boxes": [...] }`，其中 `x`、`y`、`width` 和 `height` 是原图坐标。只加载启动时通过校验的固定形状 ONNX 导出，运行时不读取 `.pt`、不调用 Python、不下载或更新模型。配置目录中未通过元数据、图结构或完整性校验的模型保留为失败状态，对应模型 ID 返回 409；完全未注册的 ID 返回 404。默认每个模型同时运行一个任务。可设置 `MAOMI_YOLO_MODEL_CONCURRENCY=2` 或 `4` 让图片和视频共享模型，并为每个活动任务使用独立会话。取值范围 1–4。所有 YOLO 模型共享 4 个会话名额、`min(4, Environment.ProcessorCount)` 个托管计算许可和 512 MiB 受控内存。模型注册时校验至少能创建一个会话。图片任务完成后可复用会话，视频租用前释放空闲工作区。

Windows 混合核主机可在启动服务前设置环境变量 `MAOMI_YOLO_WINDOWS_HIGH_QOS=1`。默认沿用系统调度。在 Windows 10 构建 16299 及以上版本，YOLO 模型加载时会尝试关闭进程的执行速度节流。该设置影响整个 Web 进程，包括其他模型、解码和请求处理。模型释放后策略持续生效。要恢复系统默认策略，可移除变量后重启服务。CPU 亲和性、进程优先级与模型并发限制仍由各自的配置控制。复测时在相同的核集合和请求序列上分别启动两个进程，比较成功吞吐、P95 和 CPU 时间。

认证通过后，图片端点最多同时接纳 36 个请求，按请求体长度合计预留 96 MiB，未知长度按 6 MiB 计。反序列化后最多排队 32 项，Base64 字符串按 UTF-16 合计 64 MiB，排队上限 3 秒。超载或等待超时返回 429。上传视频先取得模型许可再读取请求体，因此同模型并发设为 1 时，慢速上传也会占用该模型。视频上传及 RTSP 的许可采用即时获取。

Web 最多同时接纳 2 个直播任务，每个任务最多运行 1 小时或处理 108,000 帧，以先到的限制为准。两路使用同一模型时，`MAOMI_YOLO_MODEL_CONCURRENCY` 至少设为 2。还需同时处理该模型的图片时，可设为 3 或 4，给图片留出会话名额。两个直播任务仍与图片、上传视频共享全局许可。

每路直播默认最多排队 1 帧，活动帧与等待帧合计最多持有 32 MiB 的 RGB 缓冲。`MaximumFrameAgeMilliseconds` 默认 750，按本机 RGB 帧就绪后的单调时钟计时。检测前达到该阈值的帧会被丢弃。采集到结果的总延迟还包括网络传输、解码、转换和推理。帧缓冲、FFmpeg 原生参考帧和模型受控内存需分别计入容量规划。1920×1080 的部分输入可在转换时直接取出检测所需的像素，启动时仍检查完整 RGB 帧所需空间。详见[视频采样与内存实测](../../benchmarks/VisionVideo/round2-sampling/README.md)。

管理接口为 `GET /admin/models` 和 `POST /admin/models/{id}/{action}`。操作可选 `download`、`enable`、`disable`，只作用于内置清单模型。202 表示已排队，通过管理列表查看进度和失败原因。决策和分类接口使用共享的有界队列。翻译与 OCR 使用各自的队列，按模型配置并发限额，繁忙时返回 429。YOLO 每次推理使用独立会话。400 表示输入或任务不匹配，401 表示密钥不符合要求，404 表示未知模型或路径，409 表示未启用、YOLO 本地包加载失败或操作冲突。健康检查只反映进程可用性，应用启动时请通过模型列表确认所需清单模型已加载。

## 权重与数据卷

- 默认卷 `maomi-data` 挂载到 `/app/data`。文件布局为 `models/<模型 ID>/<清单相对路径>` 和 `enabled/<模型 ID>`。只让一个服务实例写入同一个卷。使用宿主目录时确保容器 UID 1654 可读写。
- 离线部署时，将 [catalog.json](../Maomi.LLM.Models/catalog.json) 对应条目的全部文件放到上述目录后启用。已有文件会验证长度和 SHA-256，校验不通过时先移走错误文件。权重由各模型仓库提供，使用前请核对其许可。
- 需要代理时给容器传入 `HTTPS_PROXY`。下载中断后重新提交即可复用 `.partial` 文件。下载、加载和卸载逐项处理，大模型可能需要数分钟。文件大小不代表峰值内存，请按实际机器容量启用模型。
- 目录仅展示内置清单中已绑定加载器的 Ready 条目。新增适配器时在 [Inference.cs](Inference.cs) 注册加载函数，并在服务项目中加入模型包引用。YOLO 本地包由 `MAOMI_YOLO_MODEL_DIR` 单独注册，不加入此清单。

## GitHub Actions 发布镜像

[Publish Docker images](../../.github/workflows/docker-publish.yml) 使用 GitHub 的 `docker` 环境。将 `DOCKERHUB_USERNAME` 和 `DOCKERHUB_TOKEN` 都配置为该环境的 Secrets，令牌需有目标仓库的推送权限。镜像仓库为 `<DOCKERHUB_USERNAME>/maomi-llm`。

推送 Git 标签触发发布。以 `v1.2.3` 为例，工作流构建两个 Linux amd64 镜像，分别启动容器检查健康状态、Blazor、Scalar、OpenAPI 和管理接口认证。两项都通过后，发布任务登录 Docker Hub，推送测试过的镜像。

| 版本 | 固定版本标签 | 滚动标签 |
| --- | --- | --- |
| JIT | `v1.2.3-jit` | `jit`、`latest` |
| AVX2 Native AOT | `v1.2.3-aot-avx2` | `aot-avx2` |

普通分支推送不会发布。选择 Actions → Publish Docker images → Run workflow 可手动试跑两个构建和容器检查，无需 Docker Hub 凭据，也不会推送镜像。

## Native AOT 与本地验证

默认构建 JIT 镜像，适合 CPU 型号不统一的部署。确认目标是支持 AVX2 的 x64 CPU 后，可构建针对该指令集的 Native AOT 版本。两种模式都把 WASM 发布到同一容器的 `wwwroot`。切换模式后仍可使用原数据卷。

```powershell
$env:MAOMI_BUILD = 'aot'
$env:MAOMI_ISA = 'avx2'
docker compose up -d --build
```

通用 AOT 构建可去掉 `MAOMI_ISA`。回到 JIT 时设置 `MAOMI_BUILD=jit` 后重新构建。AOT 优化需按具体 CPU 与模型测量，特别是依赖 SIMD 的推理内核。

本地使用仓库指定的 .NET 11 SDK，执行发布命令会自动合并前端。以下测试在临时数据目录运行，传入包含 `bge-small-zh-v1.5` 子目录的 `-ModelRoot` 会额外测试真实推理及重启恢复。

```powershell
dotnet publish src/Maomi.LLM.Web -c Release -o artifacts/web
pwsh -File tests/Maomi.LLM.Web.Tests.ps1 -Executable artifacts/web/Maomi.LLM.Web.exe -ModelRoot ./models
$env:MAOMI_DATA = "$PWD/artifacts/local-web-data"
dotnet artifacts/web/Maomi.LLM.Web.dll --urls http://127.0.0.1:8080
```
