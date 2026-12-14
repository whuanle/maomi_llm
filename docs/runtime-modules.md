# Runtime 与独立模块

## 新增模型与优化现有模型

开发与评审必须遵守[模型库优先的约束](model-package-architecture.md#强制开发约束)和迁移检查表（本地资料）。先在具体模型库验证收益，再评估复用。不得为单一模型扩展 Core 公共契约。

先按[模型包架构与 CPU 性能开发指南](model-package-architecture.md)确定代码归属。宿主负责组合模块，Core 提供资源、调度和可复用的数学内核。模型包可以拥有完整网络和专用指令路径，遵守同一套预算、取消、精度和生命周期契约。

GGUF 与 Safetensors 模型按系列显式注册适配器，文件选择见[模型加载指南](models/download-and-load.md)。独立的 [ONNX 包](../src/Maomi.LLM.Runtime.Onnx/README.md)通过 `LoadOnnx` 或 `LoadOnnxTokens` 扩展方法接入，使用同步会话。[Paddle OCR](runtime-ocr-cpu-architecture.md)提供了家族包与版本包分工的例子。

## 早期拆包与扩展契约

下表记录初次拆包时的项目和依赖。当前模块的项目引用和 NuGet 依赖以对应项目文件与[打包脚本](../tools/pack-runtime-modules.ps1)为准。

2026-12-09 新增：Core 的 `Inference` / `State` 提供有界异步任务与事务 KV，见[会话、任务与 KV cache](runtime-sessions-tasks-kv.md)。系列提供合作式步骤；旧同步模型可桥接为单步。以下历史资格不自动覆盖本次新代码，独立验证记录位于 `artifacts/runtime-sessions-tasks-kv/`。

Runtime 按模块提供 NuGet 包，测试版为 `0.1.0-beta.1`。`Maomi.LLM.Runtime` 只拥有格式/来源读取、预算/映射、同步会话/执行、通用数学与扩展协议。当前宿主显式组合 JEV、MiniLM、PP-OCRv4 与 Marian，不引用 BM25。各模型会话继续按算法系列拆分项目；Core 的资格验证不代表所有模型阶段均已完成。

| 项目 | 职责与直接依赖 |
| --- | --- |
| `Maomi.LLM.Runtime` | Core，仅 BCL，无模型包依赖 |
| `Maomi.LLM.Runtime.Embedding` | BCL 契约，无 Core 或系列依赖 |
| `Maomi.LLM.Runtime.Embedding.MiniLM` | MiniLM 算法，依赖 Core + Embedding 契约 |
| `Maomi.LLM.Runtime.Embedding.JevEmbed` | JevEmbed 算法，依赖 Core + Embedding 契约；完整模型资格另记 |
| `Maomi.LLM.Runtime.Ocr` | 图像/结果/接口，依赖 Core，不引用系列 |
| `Maomi.LLM.Runtime.Ocr.PpOcrV4` | 固定 PP-OCRv4 算法，依赖 Core + Ocr 契约 |
| `Maomi.LLM.Runtime.Translation.Marian` | Marian 算法，只依赖 Core |
| `Maomi.LLM.Runtime.Jev` | 原固定事件 JEV，只依赖 Core |
| `Maomi.LLM.Runtime.Jev.JevOS` | 独立 JevOS 实现，只依赖 Core；完整模型资格另记 |
| `Maomi.LLM.Runtime.BM25` | BM25，只依赖 Core |

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Jev;

var adapters = new ModelAdapterRegistry(JevRuntime.Adapter);
var loader = new ModelLoader(adapters: adapters);
using var model = loader.Load("maomi-jev-reference.gguf");
using var session = model.CreateJevSession();
var result = session.Run(new sbyte[16], "example.txt");
```

项目或包同时引用 Core 与所需模块。只创建 `new ModelLoader()` 时注册表为空：可以检查 GGUF 格式、目录、存储，无法执行模型。注册表复制输入并拒绝重复架构，不进行反射扫描或全局注册。其他模块入口为 `MiniLmEmbeddingRuntime.Adapter`、`PpOcrV4Runtime.Adapter`、`MarianTranslationRuntime.Adapter`；BM25 无需模型注册。公共 Embedding/Ocr 包不隐式安装或注册系列算法。

`CreateJevSession`、`CreateMiniLmEmbeddingSession`、`CreatePpOcrV4RecSession`、`CreateMarianTranslationSession` 为各模块的 extension。MiniLM、PP4、Marian 的实现类型分别位于 `Maomi.LLM.Runtime.Models.Embedding.MiniLM`、`.Ocr.PpOcrV4`、`.Translation.Marian`；没有装载所有翻译系列的 umbrella 包。`GetJevProfile()` 替代旧 JEV 属性。公开 `ModelAdapter<TProfile,TConstants>` 桥接受信任宿主代码；模型文件只提供数据。profile 基类构造时冻结 schema 顺序绑定及两个账本，Core 核对其属于本次解析目录。重复 slot 可共享权重，不能按文件目录重排。

当前源码在验证前为同一解析 reservation 增加模块临时 allowance：JEV262144B（LUT/schema/诊断）；MiniLM12582912B（schema、词表与新增source-companion解析）；PP412582912B（4MiB JSON、4MiB graph/schema临时对象、4MiB哈希/字典验证/诊断余量）；Marian4194304B（封闭schema及tokenizer blob校验）。上述适配器均最多512项新诊断。额度描述按当前模块源码记录，不能反推历史包的额度。诊断只追加，并在分配记录/增长集合前检查上限；验证回调结束即失效。`Inspect` 归还全部临时额度；`Load` 原子转换同一reservation为resident，成功后才构建常量。Core 自身的账本溢出转换为 `BudgetExceeded`；适配器验证或构建回调自行抛出的 `OverflowException` 保持原实例传播，失败路径仍释放 Core 资源。I/O异常与引擎诊断另按加载/检查协议处理。

Marian 翻译模块已实现封闭的 `maomimarian` schema/profile v1，支持该导出协议的 F32/F16/Q8_0；不会因此接受任意 Marian 或其他模型文件。常量预留32MiB，arena为47,446,016B，会话账本另加16MiB余量。输入上限为65,536 UTF-8字节、归一化后262,144字节、最终512 tokens，超限拒绝，不截断。`MarianTranslationSessionOptions.MaxNewTokens` 范围1–160；结果显式报告 `ForcedEos` / `ReachedTokenLimit`。模型质量、原始参考中的缺陷及后续平台验证由翻译模块自己的证据说明，不能据此宣称整个P6/P7已完成。

`ModelValidationContext` 提供当前文档tensor范围内的同步读取；新增safetensors路径还提供有界本地companion读取，累计开销计入适配器声明的额度。`ModelLoadContext` 只允许已验证schema slot的同步有界借用。模块不能取得Stream、WeightMapping、裸指针或可转移reservation。typed lease在slot/字节分配前核对精确adapter对象身份。常量、tensor和arena借用共用活动读取计数，回调重入Dispose后仍保留实际存储，直到借用结束。没有公开constants getter。官方BERT/OCR仅在同步 `WithConstants` 回调中使用常量owner；executor保留的graph配置无Dispose所有权。

`ModelSession` 基类持有lease，构造为protected；同线程同步operation gate、SessionBusy、关闭后拒绝、跨线程Dispose等待和同线程延后释放均由Core处理。Dispose/最终lease释放不可override，模块无法省略基类的finally释放。OOM/取消注入仅为Core internal测试缝，模块没有allocator或CPU permit公开权力。

通用数学支持rank0–5的连续张量；NCHW算子要求rank4，全部shape、输出长度与参数先检查后写，维度非负、乘积checked，具体卷积stride/pad/dilation按算子校验。输出不得与输入或shape/attribute重叠，跨类型检查对metadata和float输出双向分块，避免byte长度溢出；不读取inactive scratch。长循环响应CancellationToken，异常/取消可能留下部分输出，调用者在成功返回前不得发布结果。PP4封闭graph的32M元素/schema白名单仅位于系列包，Core无此业务限制。没有新增任意元素上限。

运行 `pwsh -NoProfile -File tools/pack-runtime-modules.ps1` 顺序生成打包清单中的项目，默认使用 `artifacts/runtime-packages/<GUID>`，构建输出隔离；指定输出目录时要求没有现成 nupkg。脚本核对每个包的实际依赖，不安装或向外部feed发布。系列拆包新增项目由各模型会话提供，根会话统一增量整合 solution 与打包清单。BM25保持原Jieba词典/术语LogicalName与数据SHA和第三方MIT文本；PP4系列包保留OpenCV通知文本。Core-only与无BM25命令的CLI不携带Jieba。自有代码未被赋予新许可证。

旧阶段报告中的源码路径、默认注册和旧API均是当时证据，保持原样；本迁移的命令、哈希和JIT/AOT结果见 `artifacts/module-split/REPORT.md`，不能用旧227证明新架构。其后的 Core 异常边界与内部helper修正已独立完成22例JIT/AOT及公开包消费者验证，并通过规格、质量审查，见 `artifacts/module-split/core-delta-s1-s2/REPORT.md`。该报告不覆盖随后各模型会话的修改。

safetensors 是后续新增 Core 迭代；其当前源码、companion接口和模块额度不继承旧 GGUF 冻结基线的AOT/长时资源资格。当前工作区的系列包构建与JIT整合记录见 `artifacts/runtime-family-integration/integration-receipt.json`，不能用该构建smoke代替新格式的完整资格。
