# PP-OCR 的 HTTP 排队与整页调度

本文记录首轮。第二轮在生产检测路由加入共享模型的多会话调度，参数、长测与整页实验的区别见[专用包报告](../specialized/README.md)。

## Web 检测接口实测

真实的 `Maomi.LLM.Web` 通过 `POST /v1/ocr/detect` 接收 JSON Base64 图片，返回 PP-OCRv6 Tiny 的水平文字框。测量包含 HTTP、JSON、排队、RGB 解码、640 × 640 检测、后处理及完整响应读取。没有执行行识别。

此前，模型实例忙时 `WaitAsync(0)` 会直接返回 429。四核、8 个闭环客户端各自收到响应就发下一张图片，在三轮各 100 页的测试中，原版仅完成 1、3、6 页，另外 290 个请求均收到 429。新版本三轮全部完成。由于原版大量拒绝，不能根据两版的成功吞吐计算模型加速倍数。

| 并发 | 成功页数 | 页/秒，中位数（范围） | P50 / P95 / P99 毫秒 | 排队 P95 毫秒 | CPU 毫秒/页 | 采样峰值 MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 300/300 | 36.41（35.46–38.52） | 25.64 / 47.95 / 59.38 | 0.003 | 57.81 | 268.60 |
| 8 | 300/300 | 43.70（41.83–44.89） | 182.90 / 227.52 / 231.95 | 195.04 | 57.97 | 290.36 |
| 32 | 300/300 | 42.26（39.55–46.63） | 744.86 / 823.60 / 829.26 | 799.47 | 59.84 | 323.01 |

8 路已经接近这批样本的最高实测吞吐。32 路排队 P95 增加约 604 毫秒。每轮 2,953 个框，三档共计 26,577 个框，坐标、顺序、分数均与单线程 `export-det` 记录一致。这是结果一致性检查，人工标注精度另算。每轮结束后调用管理 API 禁用模型并确认回到 `local` 状态。

测试环境为 Windows 11 10.0.26300、i5-13600KF、.NET 11.0 Release JIT。服务端固定逻辑 CPU 2、4、6、8，关闭分层编译，`DOTNET_PROCESSOR_COUNT=4`。本机客户端避开对应的超线程同胞。分轮更换进程，种子为 20261222 加轮号，预热 3 页。初次启动、首次调用和预热独立记录。每轮取成功请求的中位数、最近秩 P95 与 P99，再跨轮取中位数。CPU 为服务器进程用户加内核时间增量。峰值每 100 毫秒采样一次。每轮只有约 2–3 秒，内存峰值可能漏采。客户端预先校验文件哈希、编码请求体，计时从提交到响应体读完。每批墙钟从启动客户端协程到最后一条记录完成，包含客户端解析响应。没有重试。

[原始统计 CSV](web-results.csv) 包含失败和拒绝数。逐请求记录位于隔离工作树 `artifacts/ocr-cpu/http/web-new-c{并发}-r{轮次}` 和 `web-old-c8-r{1,2}`，原版第 0 轮目录为 `web-detect`。各目录包含配置和模型哈希、逐条 JSONL、预热结果、进程内存采样和日志。

## Web 配置与边界

- `MAOMI_OCR_QUEUE` 控制 PP-OCR 全局等待数量，默认 32，范围 0 至 256。设为 0 时，无立即可用模型或算力即拒绝。队满返回 429。
- `MAOMI_OCR_QUEUE_MS` 默认 5,000 毫秒，范围 1 至 600,000。测试显式使用 60,000 毫秒。超过等待上限返回 504。响应头 `X-Maomi-Queue-Ms` 以毫秒记录等候模型和 CPU 的总时间，精度为 0.001 毫秒。
- 每个已启用的模型保持原有独占会话。先异步等待模型，再按先到先服务分配 CPU。PP-OCR 总预算取 4 与进程可见逻辑核数的较小值。v6 检测器占全部额度，v5/v6 行识别每模型占 1 个。单个模型仍顺序执行。检测和识别共用一套 PP-OCR 许可，Indra、Pleias、YOLO 和其他模型仍按各自原有方式执行。
- 禁用时取消尚未执行的请求，响应 409。已经执行的调用继续受客户端中断令牌控制，完成退出后才卸载。重新启用产生新的等待令牌。排队发生在 JSON 绑定后、图片解码前，32 个 4 MiB 图片最多保留约 128 MiB 已绑定编码数据，另有 Kestrel、请求绑定与执行工作区。需在入口控制上传并发。

## 独立整页实验

`OcrHttp.dll` 是仅供本机测试的 Kestrel 宿主。仓库现有 Web 文档接口未组合 v6 检测和 v4 识别。实验宿主使用同样的 HTTP JSON Base64 传输，输出按阅读顺序排列的框、分数、文字和置信度。不得将整页结果标为生产 Web 的 `/v1/ocr/document`。

默认 v6 Tiny 检测和 v4 GGUF FP32 识别，`--mode mix` 在同一服务中逐页轮换 v4 和 v6 Tiny GGUF FP32 识别器。使用 `OcrImage.Load` 全尺寸解码和 `Crop` 借用像素。宽高比超过 320 / 48 的行统一通过 `LineFit.Prepare` 将整行缩放到 320 × 48，保留左右内容，记录 `wide` 次数。默认开启识别器 `AllowFp32Accumulation`，`--strict` 恢复原累加策略。检测器采用公开加载入口原有设置。

- `--pages` 限制正在处理的页，默认等于 CPU 数。每页 RGB24 像素上限为 16 MiB，四页合计至多 22,369,620 个像素。实验为四个活跃页配置四个单线程检测器实例。现有公开检测器各自持有会话和模型。每个识别模型只加载一次，工作线程独占识别会话。
- 解码、检测与识别共用加权许可。检测器内部使用 `--threads` 个线程，其余操作各占 1 个。宿主通过 `DOTNET_PROCESSOR_COUNT` 指定每个检测器最多使用几个线程，同时显式设置识别器总预算和线程池最低线程数。
- 每页最多一个令牌留在行队列中。取走一行后立刻将该页令牌放到队尾，空闲工作线程可处理同一页的其他行。结果按原索引回填。取消或失败会先等待全部借用者退出。`--sequential` 将同页并行度限制为 1。各行单独执行固定 320 × 48 计算图，没有通过少算 Padding 或裁掉后缀提速。这种调度也没有将若干行拼成单个推理张量。
- `queueMs` 为页面准入等待；`decodeMs`、`detectMs` 不含 CPU 许可等待，`recognitionMs` 含行队列和其 CPU 等待。阶段之和不等于完整客户端延迟。
- 过载测试使用 10 张调优图片、8 路、1 个活跃页、1 个等待位置和 12 毫秒等待上限。实测 1 次 200、8 次 429、1 次 504。主动断开一个已进入服务的请求后记录到 1 次取消，活跃页、排队、像素和 CPU 许可归零，后续成功结果与预热一致。证据见 `artifacts/ocr-cpu/http/overload`。

## 复算与复跑

从隔离仓库根目录运行。依赖 Python 3.12、aiohttp 3.13.5、psutil 6.0.0、.NET 11。先按上级目录的准备脚本生成清单及 `artifacts/ocr-cpu/det/rows.jsonl`。原始基线源码保存在本次本地归档 `artifacts/ocr-cpu/http/frozen`。重跑目录必须不存在，以免覆盖记录。若目录结构不同，可通过 `--v4`、`--det`、`--v6` 指定模型文件。

```powershell
$h='benchmarks/OcrCpu/http'
$a='artifacts/ocr-cpu/http'
dotnet run --project tests/Maomi.LLM.Ocr.Web.Tests -c Release
python "$h/verify.py" --out "$a/web-results.csv"

dotnet build "$a/frozen/src/Maomi.LLM.Web" -c Release -p:NuGetAudit=false
dotnet build src/Maomi.LLM.Web -c Release -p:NuGetAudit=false --artifacts-path "$a/verified"
$old="$a/frozen/src/Maomi.LLM.Web/bin/Release/net11.0/Maomi.LLM.Web.dll"
$new="$a/verified/bin/Maomi.LLM.Web/release/Maomi.LLM.Web.dll"
python "$h/matrix.py" --mode detect --new $new --old $old --old-clients 8 --clients 1 8 32 --threads 4 --out "$a/repeat-web"

$root=(Resolve-Path "$a/frozen").Path
dotnet build $h -c Release "-p:OcrRoot=$root" -p:NuGetAudit=false -o "$a/baseline"
dotnet build $h -c Release -p:NuGetAudit=false -o "$a/optimized"
python "$h/run.py" --split tune --overload --out "$a/repeat-overload"
python "$h/matrix.py" --mode v4 --new "$a/optimized/OcrHttp.dll" --old "$a/baseline/OcrHttp.dll" --clients 8 --threads 1 --out "$a/repeat-pages"
```

`matrix.py` 串行启动每个服务，奇数轮交换构建与并发档位顺序。可通过 `--serial <单线程整页 rows.jsonl>` 加验 v4 识别文本和置信度。单独的 `run.py` 还支持 `--cpus 2`、`--cpus all`、`--cycles 10`、`--mode line` 等参数。实际 Web 的 v6 Tiny 行入口会拒绝宽高比超过 320 / 48 的请求，预热仅选合法行，正式样本原样发送并记录 400。

## 行宽分桶、大页并发和像素上限

以下开关仅作用于独立整页宿主，默认关闭。使用同一构建、相同输入和轮次，逐次开启一个选项。先在 `tune` 上选择策略，再换成 `test` 复验。下面同时列出独立实验和组合实验。

```powershell
$h='benchmarks/OcrCpu/http'
$a='artifacts/ocr-cpu/http'
dotnet build $h -c Release -p:NuGetAudit=false -o "$a/plan"
$dll="$a/plan/OcrHttp.dll"
$common=@("$h/matrix.py",'--mode','v4','--old',$dll,'--new',$dll,'--clients','8','--split','tune')
python @common --bucket-width 64 --out "$a/width"
python @common --bucket-width 64 --chunk-lines 2 --out "$a/chunks"
python @common --large-lines 64 --large-workers 2 --out "$a/fairness"
python @common --pixel-limit 8400000 --out "$a/pixels"
python @common --bucket-width 64 --chunk-lines 2 --large-lines 64 --large-workers 2 --pixel-limit 8400000 --out "$a/combined"
```

- `matrix.py` 只为 `--new` 传入这五个选项。对照与候选可以使用同一个 DLL，从而单独观察调度变化。`--pages` 同时作用于两者。每次使用新的输出目录。默认逐轮交换顺序。提供 `--old` 且试用新调度时，自动检查同一模式、同一轮次的所有成功响应，要求图片 ID、哈希、模型、框、文字、顺序、分数和置信度全部一致。遇到失败响应会保留逐请求数据并终止一致性验收。
- `--bucket-width 64` 按 `min(320, ceil(48 × 框宽 / 框高))` 分为 1–64、65–128、129–192、193–256、257–320。每页先发较宽的桶，桶内保留原顺序。使用框索引回填结果。宽度不同可能影响预处理和重复列复用，固定图的输入尺寸仍为 320 × 48。
- `--chunk-lines 2` 每次持有一个计算许可时至多连续处理两行。若启用分桶，每次只取同一页同一桶内的行。工作线程可从不同请求的队尾交错取任务，无额外等待合批。每行依旧独立推理。每次取太多行可能延长小页等待。
- `--large-lines 64 --large-workers 2` 为至少 64 个框的页面限制两个在途任务，含等待计算许可的工作线程。调优集有 2 张、验收集有 18 张达到该阈值。硬上限也约束单页独占服务的情况，可能导致空闲核心。应同时看小页 P95、大页 P95 和吞吐。
- `--pixel-limit 8400000` 在解码前通过 Skia 解析真实尺寸，再按像素数申请共享额度。等待时不占计算许可，额度保留至所有识别任务退出。单页超限直接返回 413，等待与页面准入共用 `--wait-ms`，超时返回 504。只计算处理中的页面像素，编码请求体、解码临时区和模型工作区另计。验收集最大页面为 4,072,800 像素。
- `requests.jsonl` 另记 `headerMs`、`pixelWaitMs`、`chunks`、`moved`、`workerLimit` 和 `peakWorkers`。`queueMs` 仍只代表页面准入等待。`rounds.csv` 中 `smallP95`、`largeP95` 按实际检测框数量分组，缺省以 64 划分。`peakPixels` 记录已解码在途页面像素峰值，`reservedPeak` 记录解码前预留峰值，均包含预热。

调度正确性冒烟使用调优集两张收据，v4 和 v6 各一张。设置桶宽 64、每次至多 2 行、15 个框以上限制为 1 个工作线程、像素上限 1,400,000。29 行中有 25 行改变执行位置，分成 17 个任务，预留像素峰值 1,228,800，结束时归零。所有框、分数、顺序、文字和置信度与默认调度相同。记录见 `artifacts/ocr-cpu/http/plan-default`、`plan-bounded`、`plan-check.csv`。这次仅验证正确性。

## 最终四核 HTTP 对照

[8 路原始轮次](compared.csv)按每个引擎 100 页 × 3 轮统计，纵向可比较的整页组为 stock、native、ship、ort、ov。native 是加入门控打包前的测量。mix 使用两种识别器。detect 只测生产检测接口。不要把后两行算成单模型整页的加速。每轮上传同一顺序、每档共 8,859 个框。所有整页请求均成功，主组输出与基线逐条核对。中位数如下。

| 实现 | 页/s | P50 / P95 / P99 ms | 入队 P95 ms | CPU ms/页 | 平均核 | 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|
| 旧版 | 7.20 | 956 / 2174 / 2536 | 1007 | 552 | 3.97 | 738 |
| 预展开前 | 11.08 | 635 / 1338 / 1610 | 652 | 356 | 3.95 | 736 |
| 最终版 | 11.58 | 606 / 1269 / 1514 | 582 | 342 | 3.96 | 742 |
| ONNX Runtime | 7.32 | 952 / 2130 / 2488 | 971 | 541 | 3.94 | 655 |
| OpenVINO | 10.27 | 662 / 1542 / 1814 | 687 | 386 | 3.96 | 633 |

[http_compare.py](../http_compare.py) 复用相同的 Kestrel、队列、解码、图像处理、框提取、字典与序列化，只替换网络。4 个执行者，每个请求内部使用单线程。HTTP 复用文件实测中较快的 4 × 1 配置，未对外部引擎另扫所有 HTTP 组合。第一次生成的 ORT 诊断宿主写了分析事件，丢弃它的计时，固定使用 reference/Engines.cs，启用 profiler 会使构建脚本中止。最终两组数据在 A/http/final-ort-clean 和 final-ov-clean，包含完整输出、启动、进程采样、配置和逐轮误差。最终 C# 主组为 ship-v4，混合组为 ship-mix。统计脚本 web_report.py 再次执行配对和计时复算。

1、2、4、8、16、32 路最终版吞吐为 7.51、10.55、11.57、11.58、11.57、11.52 页/s，客户端 P95 为 301、418、868、1269、2034、3570 ms。32 路排队 P95 为 2982 ms。旧版 8 路和新版六档共 2,100 次请求无重试、无超时。业务 Web 的最后一次独立检测复测 8 路为 43.04 页/s，P95 为 226 ms，CPU 为 55.16 ms/页。与上面的 43.70 在同一波动区间。

单轮探索在 A/http/extras.csv，单页逐行串行只用约 1 核，2.78 页/s。8 路配检测内部 2 或 4 线程为 10.86、10.17 页/s。逐行轮转不等待凑批，各用户共享执行者，按原始索引回复。初期三轮调优集限制总像素 840 万、宽度分桶、两行一组、大页最多 2 个工作者后，9.76→9.07 页/s，小页 P95 从 714 变为 785 ms。保留实验选项。过载探针仅允许 1 个在途和 1 个排队，请求等待超时设为 12 ms，10 次返回 1 个成功、8 个 429 和 1 个 504。另中断一次请求，活动数与排队数归零，恢复探针 200 且与预热一致。线上代码的队列、取消与禁用由独立测试覆盖。

旧版与最终版的 8 路整页迅速占满四核。混合组交替提交 v4 和 v6 Tiny，每轮各 50 页，8 路中位 17.49 页/s、P95 817 ms。换序后不同识别器分到的框数随页面而变，按页面和模型共同核对。实际生产仅新增既有 PP-OCR 入口的排队与许可控制，未添加整页路由。

最终版持续测试使用相同进程 8 路连续 12 轮，共 1,200 页、35,436 个框和识别结果，103.19 秒，11.63 页/s。每 10 秒分窗，中位工作集从首个窗口 680 MiB 增至 723 MiB，后续完整窗口在 702–739 MiB 间波动，全程最高 796.71 MiB，末值 734.19 MiB。详见 A/http/soak 的 940 条采样、requests.jsonl、rounds.csv 和释放日志。该短程试验没有覆盖数小时常驻服务。


## 可选的 RGB24 缓冲复用

使用带 `OcrImage.LoadInto` 的 Helper 重新构建原生 Runner 和独立 Kestrel 宿主。在启动子进程前设置 `$env:OCR_REUSE_RGB = '1'` 启用实验，设为 `'0'` 恢复默认的 `OcrImage.Load`。参考实现和旧版 Helper 构建保留原路径。比较外部框架时应关闭该开关，单独记录复用实验结果。

- Runner 仅对 `page`、`line` 生效。每个 worker 在加载阶段分配 16 MiB，计入 `loadMs`，通过 `summary.json` 中的 `reuseRgb` 与 `rgbCapacityBytes` 核对。输入文件读取、已解码样本和纯网络计时方式不变。
- HTTP 宿主通过页面和可选的像素准入后，按需从进程内专用池借用一块 16 MiB 缓冲。四个在途页最多保留 64 MiB。等待此页全部行结束后归还，发生取消或异常时同样执行。初次扩容计入当轮分配。检查 `before` 与 `after` 中的 `reuseRgb`、`rgbCapacityBytes` 和 `rgbInUse`。全部请求完成后 `rgbInUse` 应为 0。池容量、运行时受控字节和进程工作集分别统计。
- 原始文件和 HTTP Base64 请求仍使用原有路径。复用只改变解码后的 RGB24 存储，转向、缩放、颜色、检测和识别处理保持相同。没有在借用时清空整块缓冲，当前页面及其裁剪只能访问本次写入的像素前缀。
- 使用两次不同的 `--out` 运行 `run.py`，保持模式、轮次和配置相同。随后通过 `python benchmarks/OcrCpu/http/verify.py --compare <默认目录> <复用目录> --out <汇总.csv>` 校验响应。比较首轮扩容和持续运行可另用 `--cycles 10`。
