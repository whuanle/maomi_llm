# OCR 按系列拆包与 Paddle 原格式加载方案

2026-12-17 新增 [Indra OCR](../../src/Maomi.LLM.Runtime.Ocr.Indra/README.md)。使用 `IndraRuntime.Load` 创建同步识别器，直接接收 `ImageView`。

2026-12-12 更新。当前实现包括 PP-OCRv3、v4、v5、v6 Tiny 和 OXR。[运行时架构与优化边界](../runtime-ocr-cpu-architecture.md) · 同权重 CPU 实测（本地资料） · NHWC 与 FP32 加速复测（本地资料）。当前 Paddle 模型使用固定 GGUF 导出，OXR 使用 safetensors 和配套文件。

## 包边界

按模型系列和推理契约隔离实现，文件格式是另一条独立维度。不能以“同为 OCR”或“同为 GGUF”合并不同架构的执行器。

| 包 | 职责 | 首期格式/状态 |
| --- | --- | --- |
| `Maomi.LLM.Runtime` | 文件与权重生命周期、内存准入、调度、取消、KV 和通用数学 | `InferenceContext.Kernels` 提供已选 CPU 模式 |
| `Maomi.LLM.Runtime.Ocr` | 像素视图、按行复制、识别结果和同步识别接口 | Gray8、RGB24，可带行填充 |
| `Maomi.LLM.Runtime.Ocr.PaddleCtc` | 固定图编译与执行、预处理、CTC、池化和缩放 | 调用 Core 的卷积与预打包线性层 |
| `Maomi.LLM.Runtime.Ocr.PpOcrV3` | 英文和中文字典、模型摘要、输出和会话入口 | 两种固定识别模型 |
| `Maomi.LLM.Runtime.Ocr.PpOcrV4` | 版本、权重和字典校验、检测专属约束、借用图像与任务入口 | 公开行识别，Det320/640 验证原始张量 |
| `Maomi.LLM.Runtime.Ocr.PpOcrV5` | Mobile 的字典、摘要、输出和会话入口 | 固定 Mobile 识别模型 |
| `Maomi.LLM.Runtime.Ocr.PpOcrV6` | Tiny 的字典、摘要、输出和会话入口 | 固定 Tiny 识别模型，6906 类 |
| `Maomi.LLM.Runtime.Ocr.Oxr` | 图像预处理、视觉编码、BF16 展开、提示词、生成与终止 | OXR-1.0，独立文档结果 |
| `Maomi.LLM.Runtime.Ocr.Indra` | 水平行检测、文字分类、上下文与中日韩识别、CTC 解码 | 固定版本四张 ONNX 图及 meta.json |

宿主显式注册所用系列的 `Adapter`。V3、V5、V6 通过 `PaddleCtcModule` 提供固定配置。V4 另行验证检测版本、空 ROI 和字典，再调用 PaddleCtc 内部实现。V4 与 PaddleCtc 使用相同版本，内部图类型不暴露给宿主。OXR 独立使用 Core 的调度和 KV 事务。

```mermaid
flowchart TD
    Host[宿主] --> V3[Ocr.PpOcrV3]
    Host --> V4[Ocr.PpOcrV4]
    Host --> V5[Ocr.PpOcrV5]
    Host --> V6[Ocr.PpOcrV6]
    Host --> Oxr[Ocr.Oxr]
    V3 & V4 & V5 & V6 --> Paddle[Ocr.PaddleCtc]
    Paddle & Oxr & V4 --> Contracts[Ocr]
    Paddle & Oxr & V4 --> Core[Runtime]
    Contracts --> Core
```

`ImageView.CopyPackedPixels` 复制可见行，跳过填充与尾部。各模型在分配前自行检查尺寸和任务限制。Paddle 的识别结果保留字符 ID 和概率，OXR 返回生成的文本、token 和终止原因。

旧版 Core 公开的 `Maomi.LLM.Runtime.Kernels.Scalar.NchwKernels` 已移除。直接调用该类的代码需要迁移。使用系列会话的应用只需同时更新相关包。PaddleCtc 根据已加载模型的 CPU 模式选择路径。无填充、步长为 1 的 1×1 卷积按连续像素向量化，保持通道累加顺序和双精度累加。普通、分组与深度卷积按形状选用 AVX2 或回退标量。OXR 在线性层中用 AVX2 展开 BF16 并保留标量回退。

PP4 公开类型位于 `Maomi.LLM.Runtime.Models.Ocr.PpOcrV4`，工厂为 `PpOcrV4Runtime`，公开 session 为 `PpOcrV4RecSession`。公共 `ImageView`、`ImagePixelFormat`、`OcrRecResult`、`IOcrRecognitionSession` 保持 `Maomi.LLM.Runtime.Models.Ocr`；结果工厂复制 spans，不建立系列包到公共包的生产 friend 依赖。V6 入口为 `PpOcrV6Runtime`，使用[离线导出工具](../../tools/model-export/export_ppocrv6_tiny.py)。

## 2026-12-12 双机基准（本轮优化前）

[Demo 与复现步骤](../../benchmarks/Maomi.LLM.Ocr.Demo/README.md) · 本地报告（本地资料） · 双机对比（本地资料） · 离线图表（本地资料）

同一份 Release 程序在 Windows 和 Ubuntu 上运行。四个行识别模型分别测标量、自动单会话和自动双会话。OXR 另测两张整页。报告保留原文、预热后逐次耗时和资源统计，标量基线取自当时的工作区。

## 2026-12-12 回归

固定模型使用仓库已有的样本和独立参考输出。V3、V5 和 OXR 从 `G:\models\maomi-bench` 读取，V4 从 `artifacts/models/gguf` 读取。所有测试均在本地 CPU 上运行。

| 行识别模型 | 完整概率对比次数 | 最大绝对误差 | 与人工文本逐字相同 |
| --- | ---: | ---: | ---: |
| V3 英文 | 12 | 1.36e-6 | 0/6 |
| V3 中文 | 12 | 5.31e-6 | 5/6 |
| V4 | 48 | 1.28e-5 | 4/6 |
| V5 Mobile | 12 | 1.48e-5 | 6/6 |
| V6 Tiny | 12 | 8.77e-6 | 5/6 |

每条文本分别用 Gray8 和 RGB24 输入。V4 另测标量、自动选择、AVX2 禁用 FMA 和 AVX2 要求 FMA 四种设置。误差列为各组最大值向上取整。逐字匹配只计算六条独立文本，保留前导空格和大小写。三条含中文，超出英文模型适用范围。其余三条中，英文模型在两行前增加空格，另一行将 `OpenAI` 识别为 `OpenAl`。样本量不足以评价其他语料。

V4 检测图使用两页原始张量分别运行 Det320 和 Det640，最大绝对误差分别为 1.37e-5 和 8.02e-5 以内，0.3 阈值掩码与参考完全相同。此项未测试从原图到文本框的处理。识别和两个检测规格分别翻转最大权重的最后一个字节，均在建立映射前被拒绝。内存不足时 `Submit` 直接拒绝请求，释放占位内存后同一会话可重试。

OXR 的 JIT 回归覆盖两种小图、六张行图和两张整页，生成 token ID 和原始文本逐例匹配独立参考。两页各对比 123 个中间张量，最大绝对误差约 0.00102234。队列取消、超时、异常、模型提前关闭和 KV 回滚通过，最终受控资源为零。这里没有验证独立的版面检测、表格或公式准确度。

Core 独立测试通过 182 项，OCR 算子和输入测试分别通过 12 项和 5 项。Windows x64 本地 NuGet 消费端在 JIT 和 NativeAOT（AVX2）下均通过 V3/V5 的 36 组对比、V4 同步识别和 OXR `tiny32`。V4 的 48 组对比和 OXR 的完整 10 例使用项目引用在 JIT 下运行。共享 CPU 上的耗时不用于推断提速比例。

本地包版本为 `0.2.0-alpha.20261212.ocr.1`，目录为 `artifacts/ocr-family-20261212/packages`。使用 `-p:UseOcrPackages=true -p:MaomiPackageVersion=0.2.0-alpha.20261212.ocr.1` 并指定本地包源可以验证包依赖。下列命令在仓库根目录使用项目引用复测。

```powershell
dotnet run -c Release --project tests/Maomi.LLM.CoreOnly.Tests -- --fixtures tests/fixtures
dotnet run -c Release --project tests/Maomi.LLM.Runtime.Tests -- --suite ocr-kernels --fixtures tests/fixtures
dotnet run -c Release --project tests/Maomi.LLM.Runtime.Tests -- --suite ocr-input --fixtures tests/fixtures
dotnet run -c Release --project tests/Maomi.LLM.Ocr.MultiModel.PublicConsumer -- --assets artifacts/ocr-inference-migration/20261209-multimodel-01a25922/assets --report artifacts/ocr-replay/results.json --iterations 1
dotnet run -c Release --project tests/Maomi.LLM.Ocr.PublicConsumer -- --model artifacts/models/gguf/rec-f32.gguf --fixtures tests/fixtures/real-models/ocr
foreach ($suite in 'ocr-plans','ocr-graphs','ocr-rec') {
    dotnet run -c Release --project tests/Maomi.LLM.RealModel.Tests -- --suite $suite --assets artifacts/model-research --models artifacts/models --fixtures tests/fixtures
}
dotnet run -c Release --project tests/Maomi.LLM.Oxr.PublicConsumer -- --references artifacts/ocr-inference-migration/20261209-oxr-01a25922/assets/reference --model G:\models\maomi-bench\oxr-1.0\model.safetensors
```

## 早期设计：Paddle 的加载与执行路线

采用“原始 Paddle 部署文件 → 受限 reader → 中立 tensor/source 目录 → 本系列闭合执行计划 → C# CPU 推理”。不强制把权重另存为 GGUF，也不把外部 Paddle/ONNX 推理结果包装成 Maomi 成绩。

1. 宿主显式选择 Paddle PIR reader，并提交固定角色的三个文件。reader 不能按模型内任意路径开文件，也不能把扩展名当成可执行支持证据。
2. 在读取/分配前由 Core 预留解析额度，打开同一组实际只读句柄。Reader 只获得同步有界读取，不取得可保留的 Stream/mapping/指针。
3. 系列 reader 验证 PIR 外壳、参数序列头、dtype/shape/长度，生成 tensor 的确切 artifact 身份、绝对 byte offset、byte length 和 layout。Metadata 文件不作为权重映射。
4. PP-OCRv6 profile 验证固定 graph/revision/hash、参数名称与 shape、算子语义、CTC 字典和预处理设置；动态控制流、未知算子/版本/压缩、外部权重引用、非预期 dtype 均拒绝。
5. Core 验证所有 tensor 的来源归属和范围，admission 后接管映射/常量，系列 session 通过 typed lease 的同步借用运行。任何失败都回收已开的文件、映射、临时额度和会话。
6. 首期可在进程内将源 PIR 编译为冻结的执行计划；权重继续引用原 `.pdiparams` 区间。折叠 BN 等变换若需要新常量副本，必须单独预留、计量并通过独立 readback，不能以“格式读取”隐藏重排或权重复制。

Paddle 读取器首期放在 `.PpOcrV6/Formats/Paddle/`，只处理该固定系列的部署变体。不要一开始建设所有 Paddle 版本/任意图的通用执行引擎；若以后另一个已实现系列确实共享字节解析，再抽为格式专包。图执行和模型算法始终留在对应系列。

ONNX 可以作为独立离线数值 oracle，必要时也可以在将来增加独立 ONNX reader；这不等于默认依赖 ORT，也不解决架构与算子的实现问题。本方案优先原 Paddle 文件路径。

## 首个 Paddle artifact 集合：已核实事实

全部源文件位于 `G:\models\maomi-bench`，按现有 `catalog.lock.json` 的固定 revision/文件长度/SHA-256 或 Git blob SHA 校验。模型卡与 `hf-api.json` 属于研究来源，不是加载必需文件。

| 固定组件 | revision | graph / params / config 字节数 |
| --- | --- | --- |
| `pp-ocrv6-small-rec` | `bd619643acac4b9650c040234da8d944476ee3f1` | 208,004 / 21,074,618 / 150,579 |
| `pp-ocrv6-small-det` | `106c97591b235f607453300d9fc8c1cad1b25488` | 229,307 / 9,817,888 / 885 |

固定文件角色/名称为 `inference.json`、`inference.pdiparams`、`inference.yml`，每个组件恰好三个只读 artifact。初期模块输入上限建议为 graph ≤1MiB、config ≤256KiB、params ≤32MiB，合计 ≤33.25MiB；这些是 PP-OCRv6 模块边界，不能成为 Core 对所有模型的硬上限。不接受 basename 别名、目录搜索、分片、压缩包或隐式下载。

两个 graph 均为 `base_code.magic=pir`、`version=3`，当前固定文件还带 `trainable=true`；它不是让 loader 进入训练模式的指令。rec 有 545 条 PIR records、151 条 parameter records；det 分别 603 / 162。records 数包含参数/shape 常量等，不等于执行神经节点数。

### 权重布局：完整解析与独立官方读回均通过

已按 Paddle 3.3.1 的固定源码 commit `7688495538f4d6c1893f084dd238a402e8f68ab6` 核实布局，并完成两个 params 文件的完整区间走查：

- 每条参数依次是 `uint32 DenseTensor version=0`、`uint64 LoD levels=0`、`uint32 Tensor version=0`、`int32 descriptor bytes`、TensorDesc protobuf、原始连续 F32LE payload。
- TensorDesc 使用 dtype=5（F32）和原始 Paddle shape；没有 GGUF 的维度反转/块量化语义。当前固定文件 rank≤5、维度为正，所有 payload 无压缩、无额外 per-row stride、无分片或外部引用。
- 合并参数按**参数名 ordinal 排序**，不是 PIR parameter record 出现顺序。先从 PIR 建立名称/shape，再按固定序列逐条比对 descriptor，最终必须精确到 EOF，不能有未消费或多余字节。
- rec 的 151 个 payload 合计 21,070,520B，序列头共 4,098B；det 的 162 个 payload 合计 9,813,412B，序列头共 4,476B。
- 每个 tensor 的 `dataOffset` 是 params 文件中的**绝对偏移**；不要另外再加 GGUF DataOffset。Payload 没有统一 SIMD alignment 承诺。
- 使用独立官方 `core.load_combine_func`，已逐一核对全部 313 个 tensor 的 shape、dtype 与完整 payload SHA，全部一致；截去最后一个字节的损坏输入在 Python `-O` 下也明确拒绝。

完整逐 tensor offset/length/shape/内容 SHA 和全部原文件 SHA 见 paddle-artifact-boundaries.json（本地资料）；官方读回证据见 official-readback.log（本地资料）。离线探测脚本为 probe_paddle.py（本地资料），官方对照为 verify_paddle_probe.py（本地资料）。这些只是格式研究，不是生产 reader 或 Maomi 已支持 Paddle 的声明。

官方源码依据：[DenseTensor 外层序列化](https://github.com/PaddlePaddle/Paddle/blob/7688495538f4d6c1893f084dd238a402e8f68ab6/paddle/phi/core/framework/dense_tensor_serialize.cc)、[TensorDesc 与 payload 写入](https://github.com/PaddlePaddle/Paddle/blob/7688495538f4d6c1893f084dd238a402e8f68ab6/paddle/phi/core/framework/dense_tensor_tostream.cc)、[PIR 参数按名称排序后读取](https://github.com/PaddlePaddle/Paddle/blob/7688495538f4d6c1893f084dd238a402e8f68ab6/python/paddle/static/pir_io.py)。源文件的离线副本位于 `artifacts/ocr-series-design/`，保留上游版权头；生产移植需要另附适用的通知与许可。

### Reader 所需 I/O 与额度

Graph 与 config 需要读取有界的小 blob：graph JSON 最大 1MiB、MaxDepth≤32，单 region/block、≤1024 records、≤512 参数、名称≤256 UTF-8 bytes、tensor rank≤5；当前文件均落在这些上限内。config 不执行 YAML tag、脚本或任意 backend/HPI 指令，第一版按固定 SHA/profile 提取受限语义或使用经过独立验证的冻结配置，不引入任意 YAML 对象反序列化。

Params 只需按单个句柄顺序扫描有界的头/descriptor（每个 descriptor 建议≤256B），根据 checked shape×element-size 跳过 payload；验证阶段若计算每 tensor SHA，以≤64KiB 同步小块读取。映射阶段只映射这一个 params artifact 的确切只读来源，保留其实际文件长度与 provenance；graph/config 保留有界的必要不可变信息，其句柄何时可关闭由 Core owner 的 artifact 生命周期契约决定。

没有解压或解密需求。读取器/适配器的临时额度可先按分别声明、累加 admission 设计，再通过测量固化；当前只提出小 blob/目录的上限，不能把离线 Python 的内存当成 C# reader 的账本。需要在 Core admission 前声明 caps，不允许先读完整 metadata 再发现超额。

## Core 扩展需求：保留旧 GGUF 公共契约

已确认耦合位于 `ModelLoader`、`ModelDescriptor`、`ModelValidationContext`、`ModelLoadContext`、`ValidatedModelProfile`、`LoadedModel`，涉及直接 GgufReader 调用、GGUF metadata/tensor 类型、单 mapping 和 DataOffset。

需要的是通用 artifact 来源与所有权层，不能让 PP6 伪造 `GgufDocument`。Core owner 已提供 初步评估（本地资料）。以下是需求名称，不是已批准的接口签名：

| 拟契约 | OCR 必需行为 |
| --- | --- |
| ArtifactSet / ArtifactId | 宿主显式三文件角色、不可变来源身份、固定句柄；不凭字符串路径或模型内引用建立信任 |
| BoundedFormatReadContext | 同步有界 metadata blob/tensor-header 读取，取消、诊断上限、callback 后失效；无裸 Stream/mapping |
| NeutralTensorDescriptor | provenance + absolute offset/length + storage encoding + logical shape/layout；Core checked 范围核对与来源归属 |
| FormatReader registration | 显式格式身份与版本，并与模型 adapter 区分；Core 空注册和 GGUF 旧入口不变 |
| Neutral profile/adapter bridge | 与旧 GGUF profile 并行或内部桥接；不能改变现有公开 GGUF 属性的类型 |
| Shared loaded storage owner | 多 artifact 部分打开/映射失败回滚、最后 lease 释放全部映射、同一预算/调度；Paddle 不另建生命周期体系 |

现有 Core 的基线和正在运行的 soak 不变。新格式扩展需要独立版本、synthetic non-GGUF reader/adapter、普通公开包消费者、多来源/预算/取消/关闭/平台资源测试；本轮布局研究不能继承成新 Core 的资格证据。

协调更新：另一个已由用户启动的 safetensors 会话正在修改共享 Core。上面的耦合诊断绑定本轮读取的 GGUF 基线，新工作可能已经覆盖部分格式扩展；必须由 Core owner 整合复用，不能分别新增两套来源/reader/lease 协议。OCR 不修补它的临时编译红、不补假接口，也不直接联系尚未纳入人类同步授权的新会话。

## 实施顺序与保持门

1. **先拆已支持的 PP4。** 将 `FixedGraphPlanProfile`、executor、preprocessor、CTC、session、adapter、OpenCV notices 移入 `src/Maomi.LLM.Runtime.Ocr.PpOcrV4/`；公共 Ocr 留输入/结果/接口。系列 namespace/factory 显式化。先补模块边界测试：公共 Ocr 不带 graph/字典/adapter，也不依赖任何系列；只装 PP4 不带 PP6 或文档模型。
2. **在同一迁移中更新使用处。** CLI/test/ben 只增量变更 OCR 项，保留各 owner 已拆出的 Marian/JEV/Embedding。旧 API 兼容桥若保留，应位于独立兼容层；不能让公共 Ocr 反向依赖 PP4 成为隐式默认系列。当前 alpha 源 API 的变更需在迁移说明中列清，不能声称无破坏。
3. **由 Core owner 实现新格式基础。** 不在 OCR 中绕过 Core 再实现私有 ModelLoader/Session/预算，不放宽 GGUF reader。新 csproj、slnx、pack/dependency gates 由 owner 增量整合。
4. **实现 PP6 reader，先拿到真实加载。** 固定上述三文件与全部 tensor 字节；验证缺失/截断/重复/错名/shape/dtype/版本/LoD/尾随字节/溢出/取消/预算回滚，再用独立官方读回验证。文件可读阶段仍禁止宣称可推理。
5. **先 PP6 small rec，再 det/page。** 固定 Paddle 独立完整概率、18,710 类字典、CTC、实际图像预处理和 CER oracle。rec 数值与生命周期通过后才 Compute=Supported。det/DB 几何/裁剪/阅读序/页面质量分别过门，不能用 rec CER 替代。
6. **独立 ben 与真实包消费者。** 逐系列分别测模型 Load、首次 Run、warm、CPU/内存/取消/最终清零，记录格式/权重 SHA/输入/actual arithmetic/ISA/线程/预热。Core 新格式、PP4 迁移、PP6 算法三组资格证据分别保存；本机已知并行任务下的速度仍只作探索性结果。

PP4 迁移保持现有原权重、原字典/plan SHA、48 组全概率≤1e-4、CTC 与取消/释放门，六条独立文本 CER=3/56、exact=4/6 不变。现有 `artifacts/ocr-runtime-validation/` 是拆包前冻结计时快照，不因为更名就重标为新包成绩。Core 无数学变化时不用重跑整套 timing，迁移本身仍要做真实数值与公开消费者 smoke。

本轮已实施 PP4 包迁移与独立 ben/普通包消费者；没有实现或修改 Core 新格式 API、PP6 生产 reader、检测公开 API 或页面流水线。Paddle 文件布局证据与新 Core 契约需求仍用于后续独立阶段，不与现有 PP4 GGUF 资格合并宣称。
