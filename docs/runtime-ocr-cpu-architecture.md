# Maomi.LLM.Runtime 的 CPU 执行架构与 Paddle OCR

2026-12-13 · [模型包架构与 CPU 性能开发指南](model-package-architecture.md) · 序列编码与专用 SIMD 实测（本地资料） · 初始实测（本地资料） · NHWC 与 FP32 复测（本地资料） · [系列与包边界](models/ocr-family-modules.md)

## 模型包的优化边界

Core 管理权重生命周期、预算、并发许可和取消。各模型包可以自行决定执行顺序、权重布局、融合规则和 SIMD 指令。适用时直接调用已有 CPU 内核。只有多个模型确实需要相同语义、精度和数据布局，且基准显示共享实现没有明显代价时，才考虑把新内核移入 Core。

- [PaddleCtc 的注意力布局](../src/Maomi.LLM.Runtime.Ocr.PaddleCtc/AttentionLayout.cs)了解 v5 Mobile 的 40 步、8 个头和每头 15 个特征，直接操作会话工作区。标量模式、排列或尺寸不匹配时调用原有转置。
- [ONNX 的图融合](../src/Maomi.LLM.Runtime.Onnx/ChannelsLast.cs)只依据算子、形状、常量和消费者关系匹配，直接调用已有 Linear。模型名称和字典不参与判断。
- 模型包自带的实现仍需遵守 CPU 策略和内存预算，保证取消、观察器和回退路径可用。性能测试应覆盖一条完整调用链，并检查输出差异。

## 设计决定

模型文件、模型语义和 CPU 执行分别演进。GGUF 适合把已知结构的权重、字典和固定计划一起交付。Safetensors 适合沿用社区权重，由适配器补足结构与配置。[Maomi.LLM.Runtime.Onnx](../src/Maomi.LLM.Runtime.Onnx/README.md) 将受支持的 ONNX 图绑定为固定形状的 CPU 执行计划。让三者复用已验证的执行计划和内核，可以独立改进性能。

```mermaid
flowchart TB
  GG[GGUF] --> A[模型架构适配器]
  ST[Safetensors] --> A
  ON[ONNX] --> IM[Maomi.LLM.Runtime.Onnx]
  IM --> G[静态张量图 TensorGraph]
  A --> D[专用模型执行器]
  A -->|PaddleCtc| G
  G --> P[依赖校验、视图别名、工作区规划]
  P --> L[模型执行计划与融合]
  L --> M[模型包内的专用实现]
  D --> M
  L --> K[CpuKernelDispatch]
  D --> K
  K --> S[标量]
  K --> V[向量算术]
  K --> X[AVX2 和可选 FMA]
  K -. 规划 .-> Y[AVX512 / ARM NEON]
  R[InferenceRuntime 预算、调度和取消] --> D
  R --> L
```

图中实线代表已有能力。Paddle 走固定 GGUF 图路线。Safetensors 目前由特定模型适配器解释。模型可直接编写专用程序，逐步生成、KV 缓存和控制流无需强制转换成静态图。ONNX 独立包通过扩展方法接入 ModelLoader，使用同步会话、共享 MemoryBudget 和 CpuScheduler。它直接执行 TensorGraph 计划，并未接入生成任务与 KV。

## 分层与引用方向

| 层 | 已落实的职责 | 扩展边界 |
| --- | --- | --- |
| [Core 图与计划](../src/Maomi.LLM.Runtime/Execution/TensorGraph.cs) | 保存逻辑张量、源类型、形状、操作名、读写槽、消费者数量和视图关系。编译得到只读计划与偏移量 | 单输出静态图，秩上限 5，工作区元素按 4 字节计。算子属性和数学语义仍由模型编译器解释 |
| [CPU 入口](../src/Maomi.LLM.Runtime/Execution/CpuKernelDispatch.Tensors.cs) | 按加载器选择向量计算或标量，实现广播、卷积、线性层、HardSwish 和 Erf | 标量策略可独立对照。尚无独立 ARM 和 AVX512 调度 |
| [ONNX 物理布局与融合](../src/Maomi.LLM.Runtime.Onnx/ChannelsLast.cs) | 在逻辑图规划后检查分支和常量，按预算预打包卷积，复用 Core 的 PackedConvolution、Linear 和激活内核 | 只在允许 FP32 累加并支持 AVX2/FMA 时启用。完整输出会话保留原图布局。可单独创建 Top1 会话（本地资料），按预算分块计算宽投影。实测与边界（本地资料） |
| [PaddleCtc 编译器](../src/Maomi.LLM.Runtime.Ocr.PaddleCtc/FixedGraphPlanProfile.cs) | 读取固定计划，解析已知属性，把常量映射为槽，检查输入数量和形状约束，匹配相邻融合 | 支持已登记模型。其他算子需先定义语义和测试 |
| [PaddleCtc 执行器](../src/Maomi.LLM.Runtime.Ocr.PaddleCtc/FixedGraphExecutor.cs) | 借用映射权重与工作区，按计划调用 Core 算子，保留诊断回调和标量路径 | 仍有按节点分派和临时绑定开销。池化、反卷积、缩放由模型包实现 |
| [识别头](../src/Maomi.LLM.Runtime.Ocr.PaddleCtc/CtcProjection.cs) | 模型加载时匹配并打包，推理时流式取得每步最佳类别与概率。CTC 合并留在模型层 | 保留完整概率路径供追踪、参考比对和未匹配图使用 |
| 版本模块 | v3 英中、v4、v5 Mobile、v6 Tiny 显式注册，分别校验模型、执行图与字典 | v4 同时保留借用式会话。检测图仅验证 v4 原始张量 |

## 从加载到一次识别

1. 宿主注册版本适配器。校验计划、权重、字典和输入输出形状后，Core 为模型常量预留预算。每个模型实例只打包一次识别头，多会话共享只读权重。
2. 编译器检查重复生产和前向引用。非恒定输入的 Reshape 与 Squeeze 只改变逻辑形状，别名延长根缓冲区的生命周期。读写同一步时不复用同一地址，常量偏移为 -1。工作区以 64 字节对齐规划。
3. 任务提交前复制 Gray8 或 RGB24 有效像素行。Core 控制并发、队列、取消、超时和临时内存。预处理固定为 1×3×48×320。按执行策略分配工作区，观察器可以读到所有节点与完整概率。
4. 连续广播按步幅合并相邻轴，把逐元素除法取模降到每个连续区段一次。等形 Add、Sub、Mul、Div 和通道广播可向量化。满足单消费者、相同输入与形状条件的 HardSigmoid 和 Mul 合成一次 HardSwish。NCT → NTC 和 NCHW → NHWC 转置按通道分块，默认严格路径使用 NCHW。v5 Mobile 和 v6 Tiny 可启用下文的连续 NHWC 路径。
5. [Conv2D](../src/Maomi.LLM.Runtime/Kernels/ConvolutionKernels.cs) 处理批次、分组、步长、填充与膨胀。[AVX2 内核](../src/Maomi.LLM.Runtime/Kernels/X86/Avx2Convolution.cs) 对 1×1 和满足宽度要求的 3、5 列卷积向量化。深度卷积通过每组一个通道执行。窄图、其他核宽和膨胀卷积等回退标量。
6. 常规 Gemm 使用 4 行 × 8 列分块。最终 Gemm → Reshape → Softmax 只有在固定 40 步、类别轴最后、权重与偏置形状匹配且中间输出没有旁路时才融合。[PackedLinear](../src/Maomi.LLM.Runtime/Kernels/PackedLinear.cs) 把 8 列权重连续排列，默认最多保留 4 行 logits，FP32 模式可扩展至 8 行。空白类直接获胜时跳过归一化。其余行计算归一化分母，并保留 FP32 概率舍入后并列时较小的类别 ID。
7. CTC 去空白、折叠重复字符，返回拥有独立存储的文本、ID、概率和平均置信度。取消或失败时不发布半成品。会话释放后由 Core 回收工作区与模型借用。

## 可选的 NHWC 与 FP32 执行

通过 `CpuKernelOptions.AllowFp32Accumulation = true` 授权降低特定内核的计算精度。仅当 AVX2 和 FMA 都可用且策略允许时，`CpuKernelDispatch.UsesFp32Fma` 才为真。该选项同时覆盖受支持的卷积、线性层、平方、Sigmoid 和 Erf 计算。模型存储仍为 FP32，旧 GGUF 和权重哈希保持不变。

1. 在模型验证回调内读取 `ModelValidationContext.Kernels`。只有声明支持该路径的模型才检查 [ChannelsLastPlan](../src/Maomi.LLM.Runtime.Ocr.PaddleCtc/ChannelsLastPlan.cs)。识别从第一层卷积到池化的闭合区域，检查跨边界依赖、输入形状、填充和步长。打包前把新增权重、偏置和诊断转置区分别计入常量与工作区上限。
2. [PackedConvolution](../src/Maomi.LLM.Runtime/Kernels/PackedConvolution.cs) 在模型加载时把 OIHW 权重转为连续的 16 输出通道块。首层从 CHW 输入直接取样，三通道 3×3 卷积一次展开最多 48 个像素，按 6 个像素计算，临时栈空间最多 5,184 字节。1×1 卷积复用 6×16 FMA 计算块，3×3 和 5×5 深度卷积沿通道计算。
3. 最后一个 3×2 平均池化把输出写回 CHW。中间残差加法、门控和激活保留通道末置顺序。v5 的标量加法、HardSwish、标量乘法和加法在依赖与偏移允许时合并为一次遍历，不跨分支合并。观察器关闭该融合，并把每个节点临时还原为原有 CHW 顺序。
4. 线性层在支持的完整块上采用 FP32 FMA，尾块保留回退路径。CTC 投影按最多 8 步生成 logits，使用向量最大值和候选筛选。归一化分母仍按原始顺序双精度累加，显式处理 FP32 概率舍入后的并列。

## CPU 工作线程

默认使用共享线程池。显式设置 `InferenceRuntimeOptions.UseDedicatedWorkers = true` 后，每个 Runtime 通过默认任务调度器的 LongRunning 选项启动固定数量的长驻工作线程，空闲时阻塞在信号量上。两种模式共享任务队列、取消、CPU 许可和关闭流程。专用线程不修改全局线程池下限，不设置 CPU 亲和性。操作系统线程栈独立于可控张量预算。

对于有稳定并发量的 CPU 服务，复用同一个 Runtime，并按可用物理核设置 WorkerCount 和 MaxCpuConcurrency。不要按单张图片创建长驻线程。低并发、短寿命或已有统一线程池治理的宿主可继续使用默认配置。

## 参考实现与取舍

参考 [SimdPaddleOCR 识别入口](https://github.com/sdcb/SimdPaddleOCR/blob/6c879aad45de8fcf870a65c9531d3bc7da72fb77/src/Sdcb.SimdPaddleOCR/PaddleOcrRecognizer.cs) 以及 SimdOnnx 的 [图编译器](https://github.com/sdcb/SimdOnnx/blob/9eb6fca69741bbba26581ed921b8d827bde8a65f/src/Sdcb.SimdOnnx/Engine/GraphCompiler.cs)、[CTC 投影](https://github.com/sdcb/SimdOnnx/blob/9eb6fca69741bbba26581ed921b8d827bde8a65f/src/Sdcb.SimdOnnx/Decoding/CtcProjection.cs) 和 [深度卷积](https://github.com/sdcb/SimdOnnx/blob/9eb6fca69741bbba26581ed921b8d827bde8a65f/src/Sdcb.SimdOnnx/Kernels/Nhwc.Depthwise.cs)。只有独立对照程序引用外部仓库。Maomi 运行库没有引入 ONNX、SimdOnnx 或 Python 依赖。

默认策略保持卷积和线性层的双精度累加顺序，便于定位输出差异。FP32 权重预打包会多保留一份最终投影权重及偏置，换取跨请求复用和更小的任务工作区。仅最终投影的常量预留增加量为 `256 + 4 × (输入特征数 + 1) × 类别数` 字节。加载预算紧张的宿主需要重算上限。

## 注意力与序列输出

PaddleCtc 将 MatMul、Softmax 和 Erf 门控交给 Runtime 派发。批次广播和形状检查由张量层统一处理，矩阵乘法按四行八列计算，保留双精度累加。行归一化由完整概率路径和 Top1 路径共享。v6 的门控融合要求中间结果只有一个消费者，并保留观察器逐层输出能力。相关数据见第三轮内核短测（本地资料）和实测瓶颈与下一轮顺序（本地资料）。

## 池化后的卷积和激活

宽度 40、高度 1 的序列沿用 NCHW。通用卷积入口完成形状、分组和别名检查，按策略派发给 [Sequence40](../src/Maomi.LLM.Runtime/Kernels/X86/Avx2Convolution.cs)。仅覆盖步长一的 1×1 和左右各补一列的 1×3。两个输出通道共享每次加载的 8 个时间步，10 个向量累加器覆盖 40 个时间步。缺失的边界项保留旧累加值。序列长度和卷积几何不匹配时走原路径。

[张量派发](../src/Maomi.LLM.Runtime/Execution/CpuKernelDispatch.Tensors.cs) 为门控和独立 Erf 提供同一个有理函数近似，避免追踪开关改变输出。范围外饱和到带符号的 1，NaN 传播。向量不足八个元素时由原实现计算。只对广播指数恰好等于 2 的 Pow 平面采用平方。详见序列优化对照（本地资料）。

## 工作区清零与图像预处理

[InferenceScratch](../src/Maomi.LLM.Runtime/Inference/InferenceScratch.cs) 首次用新数组，后续依赖每步归还时清除可写区间。[InferenceContext](../src/Maomi.LLM.Runtime/Inference/InferenceContext.cs) 把借用范围限制在任务声明的字节数，线程和生命周期检查防止跨步借用。[执行循环](../src/Maomi.LLM.Runtime/Inference/InferenceRuntime.Execution.cs) 在 finally 中归还，覆盖正常返回、让出、异常和取消。若引入未初始化分配或放宽借用范围，需要重新检查这项约束。

[图像缩放](../src/Maomi.LLM.Runtime.Ocr.PaddleCtc/ImagePreprocessor.cs) 每张图计算一次横向索引和系数。列缓存最多占用 10 KiB 栈空间，识别宽度上限 320 时最多 5 KiB。归一化使用 256 项局部查找表。栈用量单独核算，任务张量工作区大小保持不变。

## 后续实施顺序

1. 继续量化卷积和输出投影的带宽开销，并用更多真实业务样本校准置信度差异。扩展 NHWC 支持前，逐个检查模型的边界、张量别名和图分支。
2. 评估中间层矩阵预打包和多行批量执行的收益。按输入长度分组，记录批次等待、P95、吞吐和内存峰值。
3. 在 ONNX 包中扩展图融合与算子支持，在 PaddleCtc 包中优化固定模型的布局和解码。各包分别验证加载、数值与性能。跨包共享的候选内核按[模型包开发指南](model-package-architecture.md)评估。
4. 为 ARM NEON 与 AVX512 增加独立派发和真机对照，保留通用标量实现。每个后端分别跑单核、并发、内存和输出误差验证。
