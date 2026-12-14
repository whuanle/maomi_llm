# PP-OCRv4 Recognition 冻结实现契约（P5，F 已实现，独立复审待完成）

当前系列包为 `Maomi.LLM.Runtime.Ocr.PpOcrV4`。公共图像/结果/接口位于 `Maomi.LLM.Runtime.Ocr`，模型实现位于 namespace `Maomi.LLM.Runtime.Models.Ocr.PpOcrV4`；显式注册 `PpOcrV4Runtime.Adapter`，调用 `CreatePpOcrV4RecSession()`。下文原图、概率、字典和闭合 plan 契约不变；最新拆包 JIT/AOT/普通包消费者证据见 PP4 系列报告（本地资料）。旧阶段叙述保留其历史版本边界。

这是轻量 SVTR 识别模型。Package F 已通过现有 ModelLoader 接入原始图片与 CTC 识别；F 的新独立规范/质量复审仍待完成，P5 页面检测流水线仍由 G 负责。完整来源、原图和 oracle 见 研究合同（本地资料）、机器合同（本地资料）。生产执行固定 C# BCL plan，从 GGUF 读取；不读 ONNX，不加载 ORT/Paddle/Python backend。

## 真实资产与许可

源 [SWHL/RapidOCR](https://huggingface.co/SWHL/RapidOCR/tree/1cfba2e90fc938db55889873735088de210cc173/PP-OCRv4)，revision `1cfba2e90fc938db55889873735088de210cc173`。模型卡声明 Apache-2.0 并说明源于 PaddleOCR。独立 `rapidocr_onnxruntime==1.3.25` wheel 中 rec/det 模型 SHA 与下载文件逐字节相同；其源码和 Apache 通知保存在 `artifacts/model-research/source/rapidocr-1.3.25`。RapidOCR 许可固定 commit=`c4aa417d73cbf3f64fba9f03ab04f2416757624b`，PaddleOCR 许可 commit=`5cf92330404ea5860077b488557bdce2268e980e`；来源与通知见 sources.jsonl（本地资料）。未把 Apache 声明扩大为全部训练样本的许可审计。

| 资产 | 字节 | SHA-256 |
| --- | ---: | --- |
| `artifacts/models/ocr/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx` | 10,857,958 | `48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b` |
| `artifacts/model-research/ocr/rec-static.onnx` | 10,830,829 | `e0fc7a260267ff8c1ed9cd7f77410d3fcafee6bc10c132bfb8ba00451e6c06ec` |
| `artifacts/models/gguf/rec-f32.gguf` | 11,073,792 | `746e754d7e22c53661708a8e620f1c44d6da8d4fc963dd8281271db0b12300e7` |
| `artifacts/model-research/ocr/rec-static-plan.json` | 221,453 | `92b5910370c86e3bdc653488f27258019452206a2fa91e4a61ff0c7cc88c1c2c` |

GGUFv3 architecture=`maomippocrv4`，profile=`maomi.ppocrv4.rec.f32.v1`；无 `maomi.schema_version`，以精确 profile+plan hash+绑定 schema 冻结版本。`maomi.source_sha256` 是**静态折叠 ONNX** SHA，不是原始文件 SHA。`maomi.execution_plan` 是完整原UTF8 JSON，`maomi.execution_plan_sha256` 匹配以上 plan SHA；`maomi.tensor_map` 绑定 source constant→GGUF短名；整数保持 `maomi.integer_constants` 内 JSON 整数及 dtype/shape，禁止转 float 再还原。

## 固定 graph 与输入

rec-static-plan.json（本地资料） 是365个有序节点的唯一白名单：Conv38、Add98、Clip28、Mul72、Div33、GlobalAveragePool2、Relu2、HardSigmoid2、AveragePool1、Sigmoid7、Reshape18、Transpose9、ReduceMean10、Sub5、Pow5、Sqrt5、Gemm9、Slice6、Squeeze7、MatMul4、Softmax3、Concat1。BN 已离线 fold 到 Conv；shape/cast 已静态化。输出 `[1,40,6625]` 已 softmax；LN 是显式 reduce/sub/pow/sqrt/div，不得以错误 axes 的捷径代替。

固定 validator 拒绝 plan字节hash不符、metadata宣称hash与实算不符、未知节点/域、未知属性、shape改变、整数越界、重复输出、读取尚未产生的值、漏 tensor、错误 dtype、输出名变动。先验证 exact plan hash再构造有界执行对象；不解释任意 operator list。编译期生成固定节点数组也可，生成器须把原plan SHA写入代码并逐字段对 frozen inventory。通过 C# buffer lifetime planner 给定 inclusive last-use，零-copy reshape只可在明确相同值生命周期内 alias。

公共 `ImageView` 是 Gray8/RGB24、width/height/stride、只读 bytes。资源边界已实现 width,height各≤4096，数据有效跨度≤16MiB；这些是运行时资源上限，模型仍仅接收48×320。拒绝非正尺寸、stride<width*bpp、乘法溢出、长度不足及未知格式。有效长度为 `(height-1)*stride+width*bpp`，最后一行 padding无需存在；每行后 sentinel padding不是像素。输入 RGB 是 R,G,B，模型 B,G,R；Gray8复制三通道；无 alpha、EXIF旋转或自动方向。

resizeWidth=`ceil(width/height*48)`，超过320就 `InputLimitExceeded`，不压扁或悄悄裁掉。按 OpenCV INTER_LINEAR 像素中心坐标/边界夹取/字节舍入双线性缩放到 `[resizeWidth,48]`，右侧补 normalized0；BGR像素 `/255` 后 `-0.5` 再 `/0.5`，NCHW `[1,3,48,320]`。归一化0 padding等价灰127.5，不是黑色。C#与 reference-binary manifest（本地资料） 的预处理输入逐值比对，不能仅凭公式相似宣布 resize 等价。

## CTC、接口与误差门槛

6625项解码表取 GGUF `maomi.ctc_characters`，index0为blank、1..6623为固定模型内字符、6624为空格；ctc-characters.json（本地资料） 与固定 PaddleOCR字典已独立逐项验证。每步 argmax，tie选最小ID；先抑制与上一**时间步**相同的ID，再去 blank0（blank可分隔重复字符）。不 trim 空格。置信度为被选取非blank且非重复时间步概率均值；空输出为0。

已实现 `LoadedModel.CreateOcrRecSession()`，`OcrRecSession.Run(in ImageView,CancellationToken)` 返回 `OcrRecResult`，其中 caller-owned只读文本、confidence、选中ID和概率快照；不暴露arena。复用 ModelSession 门与关闭/取消语义。raw输入引用只在同步调用期间有效。

reference.json（本地资料） 和 reference.npz（本地资料） 有完整输入、概率、CTC；原ONNX对静态ONNX随机误差约3.16e-6，实际行图最大约9.09e-6，CTC完全一致。simplification-verification.json（本地资料） 和 gguf-roundtrip-verification.json（本地资料） 分别证明静态化与196个F32常量回读。

F32 C#须每个概率 abs≤1e-4、CTC IDs/text完全一致；预处理原始byte resize输出逐像素一致，归一化 float abs≤1e-6。CER按 Unicode字符、大小写、标点、首尾空格原样计算，不能加有利清洗。

实际仅6条合成行，truth共56字，CER=3/56≈.0535714，exact4/6。`Hello world`多出前导空格；`OpenAI 12345`多前导空格且I/l替换。保留这三处错误，不把 parity当语义正确。asset-manifest.json（本地资料） 包含Gray8/RGB24/PNG、stride sentinel、SHA；字体为本地微软雅黑，仅保存渲染像素，不分发字体。数据集SHA=`36176c9ce1383497583117063b2ee3f326deba8658a477f49c06d75241a388df`，不代表自然图、扫描页或生产精度。

预冻结量化门槛（本地资料）：Q8新增CER≤.02，Q4≤.05；未达标回退F32，不放宽阈值。量化资产及C#质量尚未执行，F16没有在本OCR合同预先定义质量阈值，因此不应通过沿用Q8值宣称认证。

```powershell
Get-FileHash artifacts/models/gguf/rec-f32.gguf -Algorithm SHA256
& artifacts/model-research/venv/Scripts/python.exe artifacts/model-research/verify_exports.py
# F 已注册的实际原始像素识别验收：
dotnet run --project tests/Maomi.LLM.RealModel.Tests -c Release -- --suite ocr-rec --assets artifacts/model-research --models artifacts/models
```

固定arena的峰值从真实365节点liveness导出并在分配前预留；模型映射、arena、返回结果和OS/RSS分别计量。512MiB、并发与长期稳定性由P7实测；本文没有填造容量或延迟结果。实现文件及步骤见 P4–P6计划（本地资料）。

Package F 的独立 OpenCV32-case byte oracle、严格字典内容 SHA、单 arena、取消/生命周期及当前源码 JIT/AOT证据见 F report（本地资料） 与 OCR validation（本地资料）。新相对路径像素/byte oracle位于 tests/fixtures/real-models/ocr；原始研究资产不变。完整 Runtime 仍为 C# BCL，不调用离线 Python/OpenCV。



2026-12-08 模块迁移：Core默认空注册；模型由独立模块显式组合，factory为对应包extension。[当前模块/API契约](../runtime-modules.md)。旧阶段结果与路径保留为历史证据。
