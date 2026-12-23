# NuGet 包清单与依赖架构

本文基于当前 `src/**/*.csproj`、`Maomi.LLM.slnx` 和 `Directory.Build.props` 静态整理，用于判断是否需要减少 NuGet 包数量。只统计 `src/` 下的项目，不把测试、基准和工具计入发布包。

## 结论

- 当前 `src/` 有 **40 个项目**：**37 个可打包 NuGet 项目**，3 个不可打包应用项目。
- 37 个包不是 37 套完整运行时。大量项目是任务契约、家族公共实现、模型 profile、解码器或兼容入口。
- `tools/pack-runtime-modules.ps1` 当前发布 35 个成熟包；`Vision.Video` 和 `Vision.Video.FFmpeg` 已有源码项目，但原生资产和发布验收完成前不进入统一发布清单。
- Embedding 已从 13 个包收敛为 5 个：8 个薄 profile 包已删除，类型仍保留在 `Bert`/`Encoders` 的原命名空间中。
- `Maomi.LLM.Runtime` 是主要运行时中心，但不会引用模型包；依赖方向保持为“模型/适配层 → 基础层”。
- 不能直接按项目数量裁剪到单一大包。按契约、模型家族和可选原生后端拆分，才能控制部署体积、AOT 和许可边界。

## 数量分层

| 分类 | 包数 | 包 |
| --- | ---: | --- |
| 基础设施/格式 | 4 | `Models`、`Image`、`Runtime`、`Runtime.Onnx` |
| 检索 | 1 | `Runtime.BM25` |
| Decision | 3 | `Decision.Common`、`VerdictSmall`、`WattFlash` |
| Embedding | 5 | 契约、BERT/Encoder 家族包、MiniLM、JevEmbed |
| Jev | 3 | `Runtime.Jev`、`JevOS`、`JevOS.V5` |
| OCR | 10 | 契约、便捷适配、Paddle 公共层、模型、外部运行时适配和兼容入口 |
| Translation | 6 | 6 个翻译模型家族包 |
| Vision | 5 | YOLO、ONNX 后端、图片适配、视频、FFmpeg 后端 |
| **合计** | **37** | 当前所有 `IsPackable=true` 项目 |

不可打包应用为：

| 应用 | 依赖面 |
| --- | --- |
| `Maomi.LLM.Cli` | Jev/JevOS、Decision、MiniLM、PP-OCRv4、Marian |
| `Maomi.LLM.Web` | 模型目录、多数 Embedding、Decision、JevOS、OCR、Translation、YOLO |
| `Maomi.LLM.Web.Client` | 仅 Blazor WebAssembly 外部包，不参与推理包依赖图 |

## 总体依赖图

```mermaid
flowchart TD
    Models[Maomi.LLM.Models<br/>模型目录与下载]
    Image[Maomi.LLM.Image<br/>解码/转换/预处理]
    Runtime[Maomi.LLM.Runtime<br/>权重、内存、调度、执行]
    Onnx[Runtime.Onnx<br/>ONNX 图执行]

    Embedding[Embedding 契约]
    EmbBert[Embedding.Bert]
    EmbEncoder[Embedding.Encoders]

    Ocr[Runtime.Ocr 契约]
    OcrHelper[Ocr.Helper<br/>简单图片 API]
    Paddle[PaddleCtc 公共实现]
    OcrModels[OCR 模型叶包]
    OcrCompat[Ocr.StbImageSharp<br/>兼容图片入口]

    Translation[Translation 家族包]
    Decision[Decision.Common]
    DecisionModels[Decision 模型包]
    Jev[Jev / JevOS / V5]
    BM25[Runtime.BM25]

    Yolo[Vision.Yolo]
    YoloOrt[Vision.Yolo.OnnxRuntime]
    VisionCompat[Vision.StbImageSharp]
    Video[Vision.Video]
    FFmpeg[Vision.Video.FFmpeg]

    Runtime --> Onnx
    Runtime --> EmbBert
    Embedding --> EmbBert
    Runtime --> EmbEncoder
    Embedding --> EmbEncoder
    Runtime --> Ocr
    Image --> OcrHelper
    Ocr --> OcrHelper
    Runtime --> Paddle
    Ocr --> Paddle
    Paddle --> OcrModels
    OcrHelper --> OcrCompat

    Runtime --> Translation
    Runtime --> Decision
    Decision --> DecisionModels
    Runtime --> Jev
    Runtime --> BM25

    Onnx --> Yolo
    Yolo --> YoloOrt
    Image --> VisionCompat
    Yolo --> VisionCompat
    Yolo --> Video
    Video --> FFmpeg
```

图中箭头表示“基础能力被上层引用”。例如 `Runtime --> Onnx` 表示 `Runtime.Onnx` 直接引用 `Maomi.LLM.Runtime`。

## 完整包清单

### 基础与格式包

| PackageId | 角色 | 直接项目引用 |
| --- | --- | --- |
| `Maomi.LLM.Models` | 模型目录、来源与下载 | 无 |
| `Maomi.LLM.Image` | 图片解码、格式转换、裁剪、resize、CHW/normalize | 无；外部引用 SkiaSharp 及 Win32/Linux NativeAssets |
| `Maomi.LLM.Runtime` | 权重、会话、内存预算、CPU 调度、推理基础 | 无 |
| `Maomi.LLM.Runtime.Onnx` | 原生 ONNX 图读取、验证和执行 | `Runtime` |

### 检索包

| PackageId | 角色 | 直接项目引用 |
| --- | --- | --- |
| `Maomi.LLM.Runtime.BM25` | BM25 索引、分词、快照和资源限制 | `Runtime` |

### Decision 包

```mermaid
flowchart LR
    Runtime[Runtime] --> Common[Runtime.Decision.Common]
    Common --> Verdict[Runtime.Decision.VerdictSmall]
    Common --> Watt[Runtime.Decision.WattFlash]
```

| PackageId | 角色/边界 | 直接项目引用 |
| --- | --- | --- |
| `Maomi.LLM.Runtime.Decision.Common` | 请求、分数、分类结果和共享决策内核 | `Runtime` |
| `Maomi.LLM.Runtime.Decision.VerdictSmall` | Verdict Small 网络与 profile | `Decision.Common` |
| `Maomi.LLM.Runtime.Decision.WattFlash` | Watt Flash 0.1 网络与 profile | `Decision.Common` |

### Embedding 包

```mermaid
flowchart LR
    Runtime[Runtime] --> Bert[Embedding.Bert]
    Runtime --> Enc[Embedding.Encoders]
    Contracts[Runtime.Embedding] --> Bert
    Contracts --> Enc
    Runtime --> MiniLM[Embedding.MiniLM]
    Contracts --> MiniLM
    Runtime --> JevEmbed[Embedding.JevEmbed]
    Contracts --> JevEmbed
```

| PackageId | 角色/边界 | 直接项目引用 |
| --- | --- | --- |
| `Maomi.LLM.Runtime.Embedding` | BCL-only 输入、会话和结果契约 | 无 |
| `Maomi.LLM.Runtime.Embedding.Bert` | BERT 引擎及 BGE、E5、GTE profile/runtime | `Runtime`、`Embedding` |
| `Maomi.LLM.Runtime.Embedding.Encoders` | Encoder 引擎及 Granite、MPNet、MultilingualE5、MultilingualMiniLM、Nomic profile/runtime | `Runtime`、`Embedding` |
| `Maomi.LLM.Runtime.Embedding.JevEmbed` | Jev Embed 独立网络 | `Runtime`、`Embedding` |
| `Maomi.LLM.Runtime.Embedding.MiniLM` | 原生 MiniLM 独立网络 | `Runtime`、`Embedding` |

Embedding 的发布与项目依赖已收敛为 5 个包：`Embedding`、`Bert`、`Encoders`、`MiniLM`、`JevEmbed`。BGE/E5/GTE 和 5 个 Encoder 家族的源码、公开类型、原命名空间均由 `Bert`/`Encoders` 直接提供，不再生成类型转发程序集。

### Jev 包

| PackageId | 角色/边界 | 直接项目引用 |
| --- | --- | --- |
| `Maomi.LLM.Runtime.Jev` | Jev 公共/原始模型模块 | `Runtime` |
| `Maomi.LLM.Runtime.Jev.JevOS` | JevOS 模型实现 | `Runtime` |
| `Maomi.LLM.Runtime.Jev.JevOS.V5` | JevOS V5 独立实现 | `Runtime` |

`JevOS.V5` 不通过项目引用复用 `JevOS`；它是独立模型实现，不能仅凭名字合并。

### OCR 包

```mermaid
flowchart LR
    Runtime[Runtime] --> Ocr[Runtime.Ocr]
    Image[Image] --> Helper[Runtime.Ocr.Helper]
    Ocr --> Helper
    Runtime --> Paddle[Ocr.PaddleCtc]
    Ocr --> Paddle
    Runtime --> Indra[Ocr.Indra]
    Ocr --> Indra
    Ocr --> Pleias[Ocr.Pleias]
    Paddle --> V3[Ocr.PpOcrV3]
    Paddle --> V4[Ocr.PpOcrV4]
    Runtime --> V4
    Ocr --> V4
    Paddle --> V5[Ocr.PpOcrV5]
    Paddle --> V6[Ocr.PpOcrV6]
    Onnx[Runtime.Onnx] --> V6
    Helper --> Compat[Ocr.StbImageSharp]
```

| PackageId | 角色/边界 | 直接项目引用 |
| --- | --- | --- |
| `Maomi.LLM.Runtime.Ocr` | 图片视图、识别结果与会话契约 | `Runtime` |
| `Maomi.LLM.Runtime.Ocr.Helper` | 编码图片加载、简单识别 API、像素格式转换 | `Image`、`Ocr` |
| `Maomi.LLM.Runtime.Ocr.Indra` | Indra OCR 网络和预处理 | `Runtime`、`Ocr` |
| `Maomi.LLM.Runtime.Ocr.PaddleCtc` | Paddle CTC 通用图、预处理、字典和解码 | `Runtime`、`Ocr` |
| `Maomi.LLM.Runtime.Ocr.Pleias` | Pleias Python/ONNX 外部运行时适配 | `Ocr` |
| `Maomi.LLM.Runtime.Ocr.PpOcrV3` | 固定 PP-OCRv3 profile，当前单文件入口 | `PaddleCtc` |
| `Maomi.LLM.Runtime.Ocr.PpOcrV4` | PP-OCRv4 固定图和执行逻辑 | `Runtime`、`Ocr`、`PaddleCtc` |
| `Maomi.LLM.Runtime.Ocr.PpOcrV5` | PP-OCRv5 profile 和数据源适配 | `PaddleCtc` |
| `Maomi.LLM.Runtime.Ocr.PpOcrV6` | PP-OCRv6 检测、SVTR、权重与 profile | `PaddleCtc`、`Onnx` |
| `Maomi.LLM.Runtime.Ocr.StbImageSharp` | 保留旧 PackageId，转发到 `Ocr.Helper` | `Ocr.Helper` |

`StbImageSharp` 现在是兼容 PackageId 和兼容 API，不应据此判断底层仍依赖 StbImageSharp。

### Translation 包

```mermaid
flowchart TD
    Runtime[Runtime] --> Hunyuan[Translation.Hunyuan]
    Runtime --> Index[Translation.IndexTranslate]
    Runtime --> M2M[Translation.M2M100]
    Runtime --> Marian[Translation.Marian]
    Runtime --> Plamo[Translation.Plamo]
    Runtime --> QingYi[Translation.QingYi]
```

| PackageId | 角色/边界 | 直接项目引用 |
| --- | --- | --- |
| `Maomi.LLM.Runtime.Translation.Hunyuan` | Hunyuan/Hy-MT 网络、tokenizer、KV 和量化逻辑 | `Runtime` |
| `Maomi.LLM.Runtime.Translation.IndexTranslate` | IndexTranslate 模型实现 | `Runtime` |
| `Maomi.LLM.Runtime.Translation.M2M100` | M2M100 模型实现 | `Runtime` |
| `Maomi.LLM.Runtime.Translation.Marian` | Marian 模型实现 | `Runtime` |
| `Maomi.LLM.Runtime.Translation.Plamo` | PLaMo 模型实现 | `Runtime` |
| `Maomi.LLM.Runtime.Translation.QingYi` | QingYi INT8 模型实现 | `Runtime` |

这些包都含实际网络或 token/weight 逻辑，当前不属于纯 profile 包。源码共享目录 `src/Maomi.LLM.Runtime.Translation/` 没有对应 `.csproj`，通过编译链接被多个翻译包私有编译；它不会出现在 NuGet 依赖图中，但仍是源码层耦合点。

### Vision 包

```mermaid
flowchart LR
    Onnx[Runtime.Onnx] --> Yolo[Vision.Yolo]
    Yolo --> Ort[Vision.Yolo.OnnxRuntime]
    Image[Image] --> Compat[Vision.StbImageSharp]
    Yolo --> Compat
    Yolo --> Video[Vision.Video]
    Video --> FFmpeg[Vision.Video.FFmpeg]
    ORT[Microsoft.ML.OnnxRuntime] -. 外部包 .-> Ort
```

| PackageId | 角色/边界 | 直接项目引用 |
| --- | --- | --- |
| `Maomi.LLM.Runtime.Vision.Yolo` | YOLO 公共输入、预处理、解码和推理契约 | `Onnx` |
| `Maomi.LLM.Runtime.Vision.Yolo.OnnxRuntime` | 可选 ONNX Runtime 原生后端 | `Vision.Yolo`；外部 `Microsoft.ML.OnnxRuntime 1.23.2` |
| `Maomi.LLM.Runtime.Vision.StbImageSharp` | 保留旧图片解码 API，内部桥接 `Image` | `Image`、`Vision.Yolo` |
| `Maomi.LLM.Runtime.Vision.Video` | 有界视频帧和串行检测管线 | `Vision.Yolo` |
| `Maomi.LLM.Runtime.Vision.Video.FFmpeg` | FFmpeg 原生视频解码后端 | `Vision.Video` |

## 图外共享源码

下列目录没有 `.csproj`，也不会形成 NuGet 包，但多个项目通过 `<Compile Include="..." Link="Shared/...">` 编译相同源码：

| 目录 | 作用 | 主要消费者 |
| --- | --- | --- |
| `src/ModelKernels/` | 通用投影、注意力、并行和行归约内核 | Embedding、Translation、Decision、OCR、ONNX、JevOS |
| `src/Maomi.LLM.Runtime.Embedding.Shared/` | Embedding workspace、attention、projection 等 | Bert、MiniLM、JevEmbed、Encoders |
| `src/Maomi.LLM.Runtime.Translation/` | 翻译量化、投影、BF16、attention、KV 辅助 | Translation 家族包 |

源码链接降低了 NuGet 包数量和运行时依赖，但增加了隐式耦合。包图里不会看到这些边，评审时必须另外检查编译链接。

## 减包策略

### 1. 先做的低风险整理

- 保留 2 个 `StbImageSharp` PackageId，但标为兼容适配层；新代码统一文档导向 `Maomi.LLM.Image`。
- 图片到 OCR 的便捷 API 只进入 `Maomi.LLM.Runtime.Ocr.Helper`；`Runtime.Ocr` 不引用图片解码器。
- 外部模型适配器也只接受 `ImageView`；Pleias 不引用 `Ocr.Helper`、`Image` 或 Skia。
- Embedding 的 8 个 profile 叶包已从 solution、打包和项目依赖中删除，5 个规范包可独立构建。
- 把 PP-OCRv3 的单文件定义迁入 `PaddleCtc`；保留 v3 旧包转发公开类型。
- 明确禁止在 `Runtime` 中加入模型名称、图片格式、ONNX Runtime 或 FFmpeg 依赖。

这一步同时减少源码重复、项目数量、发布包和依赖面。已有 NuGet.org 历史版本仍可见，但后续发布不会再生成 8 个旧 PackageId。

### 2. 后续可继续减少的包

| 候选合并 | 目标 | 风险 |
| --- | --- | --- |
| OCR profile | `PpOcrV3`、`PpOcrV5` 合入 `PaddleCtc` | 中；模型许可、词表和定义仍须隔离 |
| 兼容图片入口 | 两个 `*.StbImageSharp` 改名为 `*.Image` | 高；大量现有安装命令和 API 需要迁移 |

### 3. 不建议现在合并

- `Runtime`、`Models`、`Image`：职责和依赖边界不同，合并会把下载、Skia/native 资产带进纯推理包。
- `Runtime.Onnx`：格式执行器与原生模型实现分离，避免把 ONNX 能力强加给所有模型。
- `Yolo.OnnxRuntime` 和 `Video.FFmpeg`：后端选择包必须与公共抽象分离，方便纯 C#、AOT 和不带原生库的部署。
- Translation 六包、JevOS V5、PP-OCRv4/v6、YOLO：实际实现较重，按包拆分能控制部署体积和独立版本。
- `Decision.VerdictSmall/WattFlash`：虽然依赖同一 Common 包，网络和资源契约是独立实现。

## 建议的目标架构

不追求单一大包，而是控制“基础层 7 个 + 家族/实现层若干”。

```mermaid
flowchart TD
    Models[Models]
    Runtime[Runtime]
    Image[Image]
    OcrHelper[Ocr.Helper]
    Onnx[Onnx]
    Embedding[Embedding Family Package]
    Ocr[OCR Family Package]
    Translation[Translation Family Packages]
    Vision[Vision Core]
    Decision[Decision Family Package]
    Jev[Jev Family Package]
    BM25[BM25]

    OldOcr[旧 OCR 叶包<br/>兼容入口] -. 过渡期 .-> Ocr

    Image --> OcrHelper
    Ocr --> OcrHelper
    Runtime --> Onnx
    Runtime --> Embedding
    Runtime --> Ocr
    Runtime --> Translation
    Runtime --> Vision
    Runtime --> Decision
    Runtime --> Jev
    Runtime --> BM25
    Onnx --> Vision
```

推荐顺序：

1. 应用、文档、测试和基准只引用 5 个规范 Embedding 包。
2. 保留图片/视频/ONNX Runtime 原生后端的可选包边界。
3. 继续评估 OCR profile 包，不跨模型合并许可证或资源定义。
4. 用 pack 输出和消费项目验证依赖没有向 `Runtime` 反向泄漏。

## 当前实现约束

- 运行框架为 `net11.0`、`net10.0`、`net9.0`、`net8.0`。
- 默认启用 `IsAotCompatible=true`；YOLO ONNX Runtime 后端显式设为 `false`。
- 图片包当前只声明 Win32 和 Linux x64/x86 方向的 native assets；本文不把 ARM 纳入现阶段支持范围。
- `TreatWarningsAsErrors=true`，依赖合并不能通过隐藏警告或动态反射规避公开 API 变化。

## 复核方式

库存和图来自项目文件的以下字段，不依赖名称猜测：

- `PackageId`
- `IsPackable`
- `ProjectReference`
- `PackageReference`
- `<Compile Include="..." Link="Shared/...">`

再次执行清点时，应从 `src/**/*.csproj` 重新生成表，而不是手工维护固定数量；源码链接目录变化时也必须同步复核图外边。
