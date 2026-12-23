# Maomi.LLM.Runtime.Onnx

纯 C# ONNX CPU 推理扩展。支持单输入 FP32 图和多个具名 INT64 输入的词元图，输出为一个 FP32 张量。依赖同版本的 Maomi.LLM.Runtime。无需安装 Python、ONNX Runtime 或原生推理库。

## 单输入 FP32 图

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Onnx;

var loader = new ModelLoader(new EngineOptions { MaxControlledBytes = 256L << 20 });
using var model = loader.LoadOnnx("rec.onnx", [1, 3, 48, 320]);
using var session = model.CreateSession();
float[] input = new float[model.Input.Elements]; // 填入模型要求的预处理数据
float[] output = new float[model.Output.Elements];
session.Run(input, output);
```

静态输入可以省略第二个参数。动态尺寸必须在加载时一次性绑定。每个并发调用使用独立会话。模型关闭后，已有会话仍可运行，最后一个会话归还后释放权重预算。模型和会话都需要 Dispose。会话忙时拒绝重入及释放。可通过原有 ModelLoader 配置 SHA-256、CPU 策略、会话数、并发与共享预算。

## 多输入词元图

已验证的两个原始图使用不同的取向量方式。MiniLM 对有效词元做均值池化。BGE-small-en-v1.5 使用 CLS 向量，需按查询或文档选择输入前缀。配合同版本的 `Maomi.LLM.Runtime.Embedding.Bert`，可使用 `BgeTextProcessor` 从原始文本生成输入并归一化输出。两个包由宿主组合，不相互依赖。

以下示例使用 sentence-transformers/all-MiniLM-L6-v2 的原版 `onnx/model.onnx`。先加载一次权重，在创建会话时指定批量大小和序列长度。重复使用同一形状的会话，可省去再次编译的开销。

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Onnx;

var loader = new ModelLoader(new EngineOptions
{
    MaxControlledBytes = 256L << 20,
    ExpectedModelSha256 = "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    CpuKernels = new() { AllowFp32Accumulation = true }
});
using var model = loader.LoadOnnxTokens("onnx/model.onnx");
using var session = model.CreateSession(batchSize: 1, sequenceLength: 6);
OnnxTokenInput[] feeds = [
    new("input_ids", new long[] { 101, 7592, 1010, 2088, 999, 102 }),
    new("attention_mask", new long[] { 1, 1, 1, 1, 1, 1 }),
    new("token_type_ids", new long[6])
];
float[] hidden = new float[session.Output.Elements];
session.Run(feeds, hidden);
```

- 加载时检查图头和输入声明。创建会话时验证具体形状、算子和输出。模型的 `InputNames` 可供绑定，`session.Inputs` 和 `session.Output` 提供各张量的实际形状。模型关闭后已创建的会话仍可运行。
- 接受 1–16 个同形状的 INT64 矩阵，按行展开为 `[batch, sequence]`。每个名字必须恰好出现一次，顺序任意。运行期间由调用方保持输入有效。内部以有符号 32 位整数存储索引，超出范围会抛出 OverflowException。仅成功时写回输出。
- 示例返回 `last_hidden_state[1,6,384]`。生成句向量时，按每个样本的 attention_mask 对有效词元求平均，再做 L2 归一化。分词、截断、填充与池化均由调用方负责。这个模型的句向量配置最多使用 256 个词元，含特殊标记。
- 支持轴 0 的嵌入表 Gather、受限的 Cast、四维注意力掩码 Expand、标量分支 Where，以及编译时可计算的 Shape、Gather、ConstantOfShape、Mul、Equal、Where 等整数表达式。具体支持范围取决于图结构。运行中的词元值不能决定输出形状。
- 所有会话共享模型镜像。每次创建会话时临时预留 16 MiB 解析额度，持续预留 8 MiB 元数据额度和 `WorkspaceBytes + 512` 字节。并发调用需独立会话。
- 启用 FP32 快速路径后，常量二维权重的 MatMul 紧接按列加偏置时，可合并批次和序列，按 6 行 × 16 列执行 AVX2/FMA。支持偏置在 Add 的任一侧。要求内维至多 8192、列数为 16 的倍数，且中间乘积仅供该 Add 使用。
- 对于长序列，FP32 快速路径还会逐头计算两边批次和头数相同、输出列数为 16 的倍数且内维不超过 8192 的四维 MatMul。需要广播的矩阵继续使用通用内核。四维末轴 Softmax 在宽度至少为 8 时复用输出暂存指数值，按双精度求和。严格模式保持原有计算方式。

当 FP32 快速路径识别到连续的 `MatMul → 可选常量 Div → Add 掩码 → 末轴 Softmax → MatMul` 时，可以每次计算一个头的 12 行，直接生成上下文。分块缓冲已计入 `WorkspaceBytes`，与投影权重是否打包无关。

要求 Q 和 V 的形状为 `[B,H,S,D]`，K 已转为 `[B,H,D,S]`。S 在 128 至 8192 之间，D 至多 8192，两者均为 16 的倍数。支持 `[B,1,1,S]` 和 `[B,1,S,S]` 掩码。中间结果被其他节点或图输出使用、形状不符或未开启快速路径时，仍按原图执行。这些范围是内核的适用条件，模型自己的长度限制仍然生效。

### 共享投影权重

需要反复运行时，可将上例中的 `CreateSession` 换成 `CreatePackedSession`。其余输入和输出相同。

```csharp
using var shortBatch = model.CreatePackedSession(1, 6);
using var longBatch = model.CreatePackedSession(1, 256);
Console.WriteLine(shortBatch.UsesPackedWeights);
Console.WriteLine(loader.Budget.ReservedBytes);
```

第一次成功打包时，模型把符合条件的常量投影按 16 列连续排列。后续请求打包的会话共享同一份缓存，无需按形状复制权重。原始 MiniLM 示例额外预留约 40.51 MiB。这笔额度一直保留到模型关闭且最后一个会话释放。应为后续会话的工作区和编译预留余量。

如果 CPU 策略、图结构或剩余预算不允许打包，会话直接用原权重，`UsesPackedWeights` 返回 false。基础会话本身超出预算时仍会失败。普通 `CreateSession` 始终使用原权重，适合内存受限或只跑一次的场景。

## 当前边界

- 已验证 PP-OCRv3 英文与中文、v4 中文、v5 Mobile、v6 Tiny 原始识别图，输入为 `[1, 3, 48, 320]`。支持这些图使用的双标量边界 FP32 Clip、最多 5 项的原始字节 INT32 形状常量和编译时 INT32/INT64 形状转换。旧版 Paddle 图中的 `-1` 与 `?` 作为独立动态维度处理。
- 支持 IR 4–10、单个默认域 opset 11–17 的算子子集。连续行主序，最多 5 维，维度为正。只接收内嵌权重，支持 FP32 原始字节或打包 float_data，以及用于形状的短 INT64 常量和最多 4096 项的单行位置索引。文件上限 512 MiB，最多 2048 个节点、4096 个值。模型要满足独立的字段数、名字和属性限制。
- 支持 Conv、ConvTranspose、Resize、BatchNormalization、MaxPool、AveragePool、GlobalAveragePool、Add、Sub、Mul、Div、Pow、Gemm、MatMul、ReduceMean、Relu、Sigmoid、HardSigmoid、Sqrt、Erf、Softmax、Identity、Constant、Shape、Gather、Flatten、Reshape、Transpose、Slice、Concat、Split、Squeeze、Unsqueeze。具体限制由加载器校验。卷积和池化支持二维 NCHW 的显式填充、VALID 和 SAME_UPPER / SAME_LOWER。MaxPool 限单输出、无膨胀。ConvTranspose 限无偏置、无填充、步长 2 的 2×2 核。Resize 限空 ROI、整数等比放大、`cubic_coeff_a=-0.75` 和 asymmetric / floor 最近邻。`Split` 限两个或三个输出和编译时已知的正尺寸。Slice 步长为正，MatMul 输入至少二维。opset 13 起 Softmax 支持任意单轴；opset 12 及更早版本保留从指定轴展平后续维度的语义。Constant 限 tensor 属性。INT64 形状表达式只支持可在加载时求值的子集，包括短向量 `Shape/Gather/Slice` 以及 `Add/Sub/Mul/Div`、`Equal` 和 `Where`。
- 不支持外部数据、训练图、控制流、量化、自定义域、动态运行时形状、混合类型输入、通用多输入 Transformer 或任意 ONNX 模型。遇到不支持的操作会在编译阶段拒绝该图。模型输入归一化、词表、CTC 解码由调用方负责。
- 读取时保留单份文件镜像，以切片访问权重。额外预留 16 MiB 解析额度和 8 MiB 模型元数据额度。单输入 FP32 完整输出会话另按图的峰值工作区加 256 字节预留。默认总预算为 64 MiB。预算为受控资源额度，不能代表进程 RSS。使用可信来源模型，建议配置 ExpectedModelSha256。
- 默认保留 Runtime 的严格累加策略。不同图优化、浮点精度与归约顺序会造成舍入差异。`CreateSession()` 始终输出完整张量。

## CPU 快速路径

在允许 FP32 累加且支持 AVX2 和 FMA 的 CPU 上，可以这样启用图优化。

```csharp
var loader = new ModelLoader(new EngineOptions
{
    MaxCpuConcurrency = Math.Min(4, Environment.ProcessorCount),
    CpuKernels = new() { AllowFp32Accumulation = true }
});
```

处理单张 NCHW 图像时，卷积按像素或通道分块。连续的 1×1 卷积、GELU 和 1×1 卷积在满足形状与内存复用条件时共用分块缓冲区。连续两层 2×2 转置卷积可按块完成上采样。对满足条件的池化和缩放分支，计算结果直接写入拼接后的张量，省去一次整图复制。大图的池化、激活、缩放和逐通道运算也可以并行执行。每次最多使用 4 个线程，所有会话共享同一个加载器的 CPU 并发额度。`MaxCpuConcurrency` 默认为 1。启用并行卷积的会话额外预留 384 字节。

加载时检查从首层卷积到第一次 AveragePool 的单图像卷积段。符合条件时，模型预打包权重，首层直接读 NCHW，内部按 NHWC 计算，池化时恢复 NCHW。公开图、输入输出和会话工作区布局约定保持不变。卷积段存在外部引用、形状不匹配或额外预算不足时保留原布局。打包额度由同一模型的会话共享，模型关闭且最后一个会话释放后归还。

单输入 FP32 图还会独立检查 HardSwish、Erf 门控和矩阵投影的融合条件。启用 FP32 加速后，当常量矩阵乘紧接按列加常量偏置、中间结果只有一个消费者且行数至少为 8 时，宽度至少 1024 的投影或内维不超过 256 且列数为 8 的倍数的投影可使用同一线性内核。动态注意力矩阵保留原有累加方式。末轴宽度至少为 1024 的输出 Softmax 可以在输出缓冲区内暂存指数值。快速路径可能改变浮点舍入，建议用目标模型与实际输入核对容差。可通过 `loader.Kernels.UsesFp32Fma` 检查内核策略，通过 `loader.Budget.ReservedBytes` 查看共享预算占用。

## Top1 和 Paddle CTC

如果模型最后一步是沿末轴的 Softmax，可为每一行获取首个最大概率对应的类别和分数。其余轴按行主序展平。普通 Top1 调用保留所有分数。仅在类别 0 表示空白且不需要其概率时，传入 `skipZeroClassScore: true`，这会将类别 0 的分数设为零。

```csharp
using var top = model.CreateTop1Session();
var ids = new int[top.Rows];
var scores = new float[top.Rows];
top.Run(input, ids, scores, skipZeroClassScore: true);

// 可选。单条序列，额外引用同版本的 Maomi.LLM.Runtime.Ocr.PaddleCtc。
// characters 按模型类别编号排列，包含第 0 项空白占位和模型需要的末尾空格。
var text = Maomi.LLM.Runtime.Models.Ocr.PaddleCtc.CtcDecoder.DecodeTop1(ids, scores, characters);
Console.WriteLine(text.Text);
```

对于固定 48×320 的 Paddle 识别模型，安装同版本的 Maomi.LLM.Runtime.Ocr.PaddleCtc 后，可以直接把单行 RGB24 像素转换为上面使用的 `input`。每个并发会话单独复用一套缓冲区。等比例缩放后宽度超过 320 时会拒绝该输入。

```csharp
var scratch = new byte[3 * 48 * 320];
var view = new Maomi.LLM.Runtime.Models.Ocr.ImageView(rgb, width, height, stride,
    Maomi.LLM.Runtime.Models.Ocr.ImagePixelFormat.Rgb24);
Maomi.LLM.Runtime.Models.Ocr.PaddleCtc.PaddleCtcPreprocessor.Prepare48x320(in view, scratch, input);
```

创建 Top1 会话时会检查末端 Softmax 和投影。若模型不以末轴 Softmax 结束，则抛出 NotSupportedException。支持 FP32 快速路径且匹配宽度至少为 1024 的常量 MatMul + Add 或 Gemm 及其兼容视图时，可以分块投影。其他符合末轴 Softmax 的图使用完整图后取最大值。用 `UsesStreamingProjection` 和 `UsesPackedWeights` 查看实际路径。

Top1 会话按 `WorkspaceBytes` 加 512 字节预留，包含暂存结果的空间。同一模型首次有足够预算时额外打包一份投影矩阵并保留至模型及全部会话释放。打包额度不足时使用原权重。整个会话的预算仍需满足。多序列输出应按各自的时间步切片后分别解码。
