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
| /v1/translations | qingyi-mt-140m | `input`、`source`、`target`，如 en 和 zh | text |
| /v1/classifications | verdict-small | `input`、`labels` 字符串数组 | label、confidence |
| /v1/decisions | jevos-v4 / jevos-v4-q4 / jevos-v5 | `evidence`、`question` | answer、yesProbability |
| /v1/vision/detect | 本地 YOLO 包目录名 | `image`，可选 `confidence`、`iou` | `boxes` 数组，元素含 x、y、width、height、classId、className、confidence |
| /v1/ocr/line | pp-ocrv6-tiny-rec-gguf-f16 | `image`，裁好的文字行 | text、confidence |
| /v1/ocr/detect | pp-ocrv6-tiny-det-onnx | `image`，正向页面 | 文字框数组，含 x、y、width、height、score |
| /v1/ocr/document | indra-ocr | `image` | text、termination |

JevOS 根据模型 ID 加载对应的量化包。`jevos-v4` 和 `jevos-v5` 分别使用 v4、v5 的 Q8_0 权重，`jevos-v4-q4` 使用 v4 的 Q4_K_M 权重。

```powershell
$body = @{ model = 'jevos-v4-q4'; evidence = 'The store is closed on Sundays.'; question = 'Is the store open on Sunday?' } | ConvertTo-Json
Invoke-RestMethod http://localhost:8080/v1/decisions -Headers $headers -Method Post -ContentType application/json -Body $body
```

在「整页识别」下启用 [Indra OCR](../Maomi.LLM.Runtime.Ocr.Indra/README.md) 后，以上三个 OCR 接口都可使用 `model = 'indra-ocr'`。整页接口逐行返回以换行符分隔的纯文本，`termination` 为 `Completed`。输入应为正向横排图片。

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

`confidence` 和 `iou` 可省略，默认分别为 0.25 和 0.45；两者都必须位于 `[0,1]`。成功响应为 `{ "boxes": [...] }`，其中 `x`、`y`、`width` 和 `height` 是原图坐标。只加载启动时通过校验的固定形状 ONNX 导出，运行时不读取 `.pt`、不调用 Python、不下载或更新模型。配置目录中未通过元数据、图结构或完整性校验的模型保留为失败状态，对应模型 ID 返回 409；完全未注册的 ID 返回 404。每个模型一次只接受一个检测请求，繁忙时返回 429，每次请求使用独立会话；所有本地 YOLO 模型共享 4-session 预算，跨模型共享资源耗尽时新请求同样返回 429。

管理接口为 `GET /admin/models` 和 `POST /admin/models/{id}/{action}`。操作可选 `download`、`enable`、`disable`，只作用于内置清单模型。202 表示已排队，通过管理列表查看进度和失败原因。决策和分类接口使用共享的有界队列。其他内置清单模型逐模型单次进入，繁忙时返回 429。YOLO 每次推理使用独立会话。400 表示输入或任务不匹配，401 表示密钥不符合要求，404 表示未知模型或路径，409 表示未启用、YOLO 本地包加载失败或操作冲突。健康检查只反映进程可用性，应用启动时请通过模型列表确认所需清单模型已加载。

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
