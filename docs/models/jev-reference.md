# JEV 固定参考模型

此资产是 llm.asm 合成事件工作流的固定整数参考权重，用于验证存储、整数运算与会话协议。它不是通用语言模型，也没有在此验证真实威胁检测质量或生产性能。Task 5 完成离线导出与静态检查，Task 6 完成 Load/只读映射与租约预算，Task 7 通过 C# 从 GGUF 执行的原始 500 条单步数学 parity 和人工边界，Task 8 完成公开会话、零状态连续链、取消提交和释放验证。CLI 与 NativeAOT 发布留待 Task 9。

源仓库为 [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm)，固定提交 `31ec3af03ce17c3179488357e24adcf0b3db738e`，源路径 `05-ebpf-jev/ml/out/ebpf_jev_model.bin`。原始 [SOURCE.md](../../tests/fixtures/jev/SOURCE.md)、[MIT 通知](../../tests/fixtures/jev/llm-asm-LICENSE.txt)、rawbin 和 500 条 [parity_vectors.json](../../tests/fixtures/jev/parity_vectors.json) 保持原样。源权重与协议文档适用该仓库 MIT；GGUF/类型规范固定 GGML 提交 `4b326040f9303c302abf1ab9703261be2286b167`，其 [MIT 通知](../../tests/fixtures/gguf/ggml-LICENSE.txt) 已保存。

| 文件 | 实测字节数 | SHA-256 |
| --- | ---: | --- |
| [ebpf_jev_model.bin](../../tests/fixtures/jev/ebpf_jev_model.bin) | 21,280 | `AFA761AC56556F1B3D185417198861FA2DF32CFA1D92EC7594D31B9662440313` |
| [maomi-jev-reference.gguf](../../tests/fixtures/jev/maomi-jev-reference.gguf) | 22,880 | `E210C711507AAC710B1D6D0E8D64F33E232E3E16308AA8C23C664EBC6DBD5E63` |

[export-manifest.json](../../tests/fixtures/jev/export-manifest.json) 记录输入/输出摘要和长度、源提交与路径、许可来源、源 reserved 三字节 `[0,0,0]`、typed metadata、tensor 的源范围和 GGUF 相对/绝对 offset。清单不向 GGUF 注入时间或本机路径。

GGUF 为 v3、小端、单文件，alignment=32；目录结束后零填充到数据区绝对位置 **832**。张量有效字节共 **22,032**；数据区物理长度 22,048，另有 b2 与 LUT 之间 16 字节零 padding。源头 magic 是 uint32 `0x4A455631`，小端物理字节 `31 56 45 4A`，不能按 ASCII `JEV1` 检查。

metadata 使用下表顺序，STRING=8，UINT32=4。除指定常量外，数值从源 header 读取。该模型没有浮点量化张量，未设置 `general.quantization_version`。

| key | 类型 | 固定参考实际值 | 源字节位置 |
| --- | --- | --- | --- |
| `general.architecture` | STRING | `maomijev` | 导出协议 |
| `general.name` | STRING | `maomi-jev-reference` | 导出协议 |
| `general.alignment` | UINT32 | 32 | 导出协议 |
| `maomi.profile` | STRING | `jev.int8-recurrent.v1` | 导出协议 |
| `maomi.schema_version` | UINT32 | 1 | 导出协议 |
| `maomi.reference_revision` | STRING | `llm.asm:31ec3af03ce17c3179488357e24adcf0b3db738e` | 来源固定提交 |
| `maomi.jev.model_gen` | UINT32 | 1 | 4..7，小端 uint32 |
| `maomi.jev.shift1` | UINT32 | 6 | 8，uint8 |
| `maomi.jev.shift2` | UINT32 | 6 | 9，uint8 |
| `maomi.jev.emb_shift` | UINT32 | 3 | 12，uint8 |
| `maomi.jev.thresh_deny` | UINT32 | 192 | 10，uint8 |
| `maomi.jev.max_uncertainty` | UINT32 | 127 | 11，uint8 |

六个 tensor 使用下表顺序。维度为 **GGML 原序，ne[0] 连续**，不是数学矩阵行列写法。I8 type=24 精确保留有符号字节补码；I32 type=26 使用小端。除 LUT 扩宽外直接复制源 bits，没有训练或重新量化。

| tensor | 类型 / GGML 维度 | 源 offset / bytes | GGUF relative offset | GGUF absolute offset | 有效 bytes |
| --- | --- | --- | ---: | ---: | ---: |
| `jev.emb` | I8 `[16,1024]` | 16 / 16,384 | 0 | 832 | 16,384 |
| `jev.w1` | I8 `[64,64]` | 16,400 / 4,096 | 16,384 | 17,216 | 4,096 |
| `jev.b1` | I32 `[64]` | 20,496 / 256 | 20,480 | 21,312 | 256 |
| `jev.w2` | I8 `[64,4]` | 20,752 / 256 | 20,736 | 21,568 | 256 |
| `jev.b2` | I32 `[4]` | 21,008 / 16 | 20,992 | 21,824 | 16 |
| `jev.sigmoid_lut` | I32 `[256]` | 21,024 / 256 | 21,024 | 21,856 | 1,024 |

原 LUT 为 U8，将每个值 `v` 写成 `struct.pack('<i', v)`，全部范围为 0..255。没有自造 U8 tensor type。静态 Inspect 会检查完整 I32 而非只看最低字节，然后保留 256 字节只读常量；该 Inspect 路径不映射或执行普通权重；Task 6/7 的 Load/kernel 路径另行通过活租约读取只读映射。

数学契约固定为源提交的 [SPEC_CONTRACT.md](https://github.com/alesha-pro/llm.asm/blob/31ec3af03ce17c3179488357e24adcf0b3db738e/05-ebpf-jev/SPEC_CONTRACT.md)、[fixed_point.py](https://github.com/alesha-pro/llm.asm/blob/31ec3af03ce17c3179488357e24adcf0b3db738e/05-ebpf-jev/ml/fixed_point.py) 和 [ebpf_jev_common.h](https://github.com/alesha-pro/llm.asm/blob/31ec3af03ce17c3179488357e24adcf0b3db738e/05-ebpf-jev/bpf/ebpf_jev_common.h)。以下协议已在 Task 7 标量路径实现；Task 5 的原始工作仅保存协议和资产：

- host 提供事件特征 `x[0..15]`，不能由模型导出器猜测：事件/受保护对象类别、打开模式、可执行文件类别、fork 深度、目的地址类别和端口桶、时间桶、计数、继承标记、allowlist hint，12..15 保留为零。模型输入 `x[16..31]` 为文件名 embedding；上一时刻 `h[0..31]` 形成总共 64 个有符号 INT8 输入。根状态为零。
- 文件名按 UTF-8 字节处理，先取前 64 字节，再在首个 NUL 截止；不按 Unicode 字符截断。对全部重叠三字节 gram，每个 gram 从 FNV-1a 初值 2166136261 开始，以 `((hash ^ byte) * 16777619) mod 2^32` 更新，桶为 `hash & 1023`。累加对应 16 维 I8 行，INT32 算术右移 `emb_shift`，clamp 到 -128..127。长度不足三个字节、空名或无字符串时 embedding 为零。
- 第一层 `a[j] = b1[j] + sum(in[i] * w1[j,i])`，有符号 INT32 累加/回绕，算术右移 `shift1` 后 clamp 到 0..127，共 64 维 hidden。下一状态取 hidden 的前 32 维。
- 第二层 `b[k] = b2[k] + sum(hidden[j] * w2[k,j])`，同样 INT32 累加/回绕，算术右移 `shift2` 后 clamp 到 -128..127，得到四个 logits。输出 `score[k] = lut[logit[k] + 128]`，为 0..255 整数，不在推理时重算浮点 sigmoid。
- 四个 head 依次为 exfil_risk、evasion_chain、benign_dev_workflow、uncertainty。阈值为元数据；源宿主策略还包含确定性 deny floor 和事件采集，这些不属于本资产的通用检测能力。

重复导出得到相同 GGUF 摘要。独立官方 `gguf==0.19.0` reader 验证 12 项 typed metadata、六项目录、形状、offset 和全部 22,032 个有效张量字节；C# `ModelLoader(new EngineOptions()).Inspect` 实测为 `Valid / Supported / Supported`、WeightBytes=22,032，profile 实际值与源一致。这里的 Compute=Supported 是 Task 4 的静态 schema 能力判断；Task 7 数学 parity 的执行证据另见下节。命令与测试结果见 阶段记录 Task 5（本地资料）；复现入口见 [工具说明](../../tools/model-export/README.md)。


## Task 7 标量执行契约

`JevFeatureEncoder` 对 host 提供的 `structuredFeatures[16]` 与文件名前缀生成 `input[32]`。原始 byte-span 入口保留首 64 字节（含跨 UTF-8 字符边界的部分字节），然后在首 NUL 停止。string 便捷入口只编码最多 65 个 UTF-16 code unit 到固定 195-byte 栈缓冲，再按同一规则处理；即使首 64 字节切在中文/emoji 内部也与完整 `Encoding.UTF8.GetBytes(name)[..64]` 一致，不为任意长 string 创建完整字节数组。UTF-8 的无效 UTF-16 替换采用 BCL 默认行为；byte-span 入口不尝试解码/修复原始字节。

不可变内部 `JevModel(LoadedModel, ModelLease)` 绑定同一个 model 的活租约与已验证 profile；跨 model 租约明确拒绝。`Encode` 与 `Forward` 只在 lease 的同步 callback 内访问普通张量。embedding/W1/W2 直接从映射读取；小端偏置每次读入最多 256B 的有界 I32 栈 scratch（可完整容纳 b1 tensor），已计入 kernel 的 392B stack payload。不复制整个模型或密集 I8 矩阵，不创建 FP32 模型副本或 heap scratch，未隐藏持久 bias 缓存。`ReadOnlySpanAction` 的三层转发带 `where TArg : allows ref struct`，callback 参数中仅传递有界栈 span，映射 span 从不逃逸。Task 6 的关闭/admission/活动读计数与预算释放语义保持不变。

`Forward(input[32], previousState[32], ct)` 计算临时 hidden/logits/scores，不修改输入或 previousState；长度不符抛 `ArgumentException`。每层逐行检查取消，文件名逐 gram 检查取消，返回结果前再检查一次；`OperationCanceledException` 保留 token。状态提交与会话排他操作留给 Task 8。已关闭模型的现有活租约仍可运行，disposed 租约拒绝读取。公开 `JevResult` 只有只读 `Logits[4]`、`Scores[4]`、`NextState[32]`；每次构造分别复制数据并使用只读包装，后续运行、调用方输入修改或解除映射均不会改变旧结果。

从固定 GGUF 加载后，独立的原始 500 行向量分别验证完整 input（含 embedding）、32 个 next-state、4 个 logits 和 4 个 scores，输出 `JEV parity: 500/500 PASS (embedding/state/logits/scores)`。每行显式使用 fixture 的 h，这属于单步数学 parity，不能替代 Task 8 的真实连续会话链。额外边界用 rawbin 的独立 embedding oracle、合成合法 GGUF、宽位数取模数学 oracle 和手算期望覆盖 signed -128、INT32 Max/Min 回绕、shift=0/30、非 sigmoid LUT 与端点。

Task 8 接入签名、固定栈 payload 和实际分配见 Task 7 阶段记录（本地资料）。未新增 SIMD、ThreadPool、Q8 计算或外部后端。

## Task 8 公开会话契约与 SDK 示例

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Jev;

var adapters = new ModelAdapterRegistry(JevRuntime.Adapter);
ModelLoader loader = new(adapters: adapters);
using LoadedModel loaded = loader.Load("maomi-jev-reference.gguf");
using JevSession session = loaded.CreateJevSession();
Span<sbyte> features = stackalloc sbyte[16];
features.Clear(); // Host 在这里填本步事件特征；不会传入 previousState。
JevResult first = session.Run(features, "example.txt"u8);
JevResult second = session.Run(features, "第二个事件.txt");
Span<sbyte> state = stackalloc sbyte[32];
session.CopyState(state);
session.Reset(); // 下一次从零状态开始。
```

模块迁移后，公开抽象 `ModelSession : IDisposable` 采用 protected lease构造；Core非virtual Dispose最终释放lease。公开 `JevSession` 为sealed并由JEV模块提供extension factory；[当前契约](../runtime-modules.md)。每个 `LoadedModel.CreateJevSession()` 先原子取得一个共享 slot 和 2048B workspace 租约，再创建 session/state/gate/math；构造异常归还租约。每个会话独立持有初始全零的 32-byte 状态，host 每个事件流持有一个 session；没有全局流 ID 字典或外部初状态注入。

`Run(ReadOnlySpan<sbyte> structuredFeatures, ReadOnlySpan<byte> filenameUtf8, CancellationToken = default)` 与同义 string overload 要求恰好 16 个特征；名称遵循前述 64-byte/NUL 协议，任意长 string 只转换有界前缀。`Reset()` 清零，`CopyState(Span<sbyte> destination)` 要求容量至少 32，仅写前 32 字节。Run、Reset、CopyState 共用不等待活动操作结束的门：已有操作时返回 `SessionBusy`；关闭后返回 `Disposed`。状态计算、提交、重置和复制都在同一排他门内，不观察部分提交；不同会话可独立运行。返回快照与 CopyState 目标都不 alias 内部状态。

Run 先验证，再在私有 input32 与临时结果上计算。在最终取消检查成功的位置建立**逻辑提交点**，随后复制 32-byte 新状态，返回结果，提交后不再检查取消。提交点之前的取消抛带原 token 的 `OperationCanceledException`，旧状态逐字节不变；与提交点竞争且落在其后的取消不能撤销成功结果。计算抛异常时 finally 归还操作门。内部 checkpoint 接口仅供测试注入，覆盖已预留 lease 后的构造与提交边界；公开 factory 永远传 null，没有公开用户回调；同步屏障与构造故障实现只存在于测试程序集。预取消、提交前/后取消均逐阶段验证预算/slot保持，构造故障另证实 factory catch 归还租约并可立即重试。

`LoadedModel.Dispose()` 关闭新会话入口（`ModelClosing`），已有会话可继续使用。`JevSession.Dispose()` 先关闭操作入口，再等待当前同步操作安全退出，最后归还 slot/workspace/lease；重复和并发 Dispose 幂等。内部 checkpoint 若在操作线程重入 Dispose，释放延迟到该操作 finally，不会提前解除映射。最后一个会话退出才可能回收已关闭模型的 mapping/resident；SDK 应同时确定性 Dispose session 与 loaded。

原 JSON 的 100 条五步链中，**偶数 50 条初始 h 为零，奇数 50 条初始 h 为随机非零**。因此公开零状态会话的直接原结果验证为 **50 链 / 250 步**；另复用原 100 链全部 features/name，从原 rawbin 的独立宽整数 oracle 重新计算零状态期望，验证 **100 链 / 500 步**由 session 自行 carry。后者是重新基线，不能称为原 500 条状态链结果。Task 7 的原始 **500/500 单步 parity** 仍保留并全量通过，未改原始向量或权重。

本环境 Release/JIT 热身后构造分配 **288B/session**（含 reservation/lease/gate/state/math），固定栈 payload 峰值 **424B**（input32 + kernel392；string 分支为 input32 + encoder259）。最终提交前的临时 result 实测 232B，三项合计 **944B**，低于 2048B 策略额度并留有控制余量；返回后的快照为 caller-owned，长期保留另计。1000 次 Run/CopyState/Reset 仅产生 232,000B 快照，无额外 managed 热路径 scratch。payload 不是实际 CLR 栈框架/RSS 测量，布局分配数字也不是跨运行时保证。完整测试/限制见 Task 8 阶段记录（本地资料）。


## Task 9 CLI 与 NativeAOT

从根目录直接运行：

```powershell
dotnet run --project src/Maomi.LLM.Cli -c Release -- inspect tests/fixtures/jev/maomi-jev-reference.gguf --json
dotnet run --project src/Maomi.LLM.Cli -c Release -- run-jev tests/fixtures/jev/maomi-jev-reference.gguf --events tests/fixtures/jev/events.jsonl
```

新增 `events.jsonl` 是原 `parity_vectors.json` sequence=0 完整五步，仅投影 `features=x[:16]` 与 `name`；原rawbin/GGUF/vectors/export-manifest均未修改。CLI仅给session当前事件，不注入previousState。输出每行含数字数组logits4、scores4、nextState32，五步逐值对原向量验证。此样本是原始全零初始状态的第0组，不代表把原100组都改成零状态。

### CLI 输入与退出码

`inspect` 仅读取有大小限制的目录、元数据与必要的小常量，不读取完整权重或计算其哈希。可选参数 `--json` 会输出格式、架构和计算支持状态，以及具体问题、张量形状、类型、字节数和资源估算。未验证的信息标记为 `null` 或 `NotEvaluated`。

模型文件必须可读且支持随机访问。Windows 的 `NUL` 等字符设备无法用于模型映射，CLI 会返回 `IoError`，退出码为 1。事件流只需可读，可以使用命名管道。

`run-jev` 为每个文件创建一个初始状态全零的会话，按顺序处理事件。每条输出包含 `line` 和三个数字数组 `logits[4]`、`scores[4]`、`nextState[32]`。以下是一条有效事件。

```json
{"features":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"name":"example.txt"}
```

- 每条事件只能包含 `features` 和 `name` 各一次。`features` 必须是 16 个取值在 −128 到 127 之间的 JSON 整数，`name` 必须是有效的 Unicode 字符串。
- 文件使用无 BOM 的 UTF-8 编码，支持 LF 或 CRLF，末行可省略换行符。空文件表示零个事件，空行则会报错。
- 最多允许 10,000 行，每行最多 16,384 字节。换行符不计入长度，只有紧邻 LF 的一个 CR 可以排除。读取器在写入超限字节前拒绝该行。
- 每条事件独立提交。后续行出错或用户取消时，已输出的结果仍然有效。

| 退出码 | 含义 |
| --- | --- |
| 0 | 检查确认模型可执行，或运行成功 |
| 1 | 数据损坏、结构或事件格式错误、I/O 错误 |
| 2 | 命令参数错误 |
| 3 | 不支持或仅能识别部分内容 |
| 4 | 超出资源或输入上限 |
| 5 | 用户取消（Ctrl+C 或 Ctrl+Break） |

同时出现多项问题时，数据损坏或 I/O 错误优先于资源超限，资源超限优先于不支持。

### C# SDK 示例

引用 `Maomi.LLM.Runtime` 和 `Maomi.LLM.Runtime.Jev` 后即可创建会话。有关模块注册的细节，参阅[模块依赖与扩展契约](../runtime-modules.md)。

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Jev;

var adapters = new ModelAdapterRegistry(JevRuntime.Adapter);
ModelLoader loader = new(adapters: adapters);
using LoadedModel loaded = loader.Load("maomi-jev-reference.gguf");
using JevSession session = loaded.CreateJevSession();
sbyte[] features = new sbyte[16]; // host 填入当前事件的结构化特征
JevResult result = session.Run(features, "example.txt");
// 每个事件流持有自己的 session；下一次 Run 自行沿用状态。
```

### 实现与验证

有界reader使用固定4096B读取块和16385B行缓冲（额外1B仅供CRLF边界）；不读取stream.Length/Seek，不增长缓冲。最多10000个物理记录，每行有效payload最多16384 UTF-8字节；JSON和string在有界行之后解析。包括CLI解析、输出和调用方保留结果的内存均在Runtime session workspace策略之外，不把2048B写成整个CLI内存上限。

CLI使用显式DTO与System.Text.Json源生成，未序列化object类型的GgufValue.Value；scores用int[]防止byte[]的Base64行为。Strict UTF-8、name字符串类型与无效Unicode、features元素kind/整数/范围分别校验，错误转简洁JSON stderr和退出码，不暴露堆栈。一个run命令持有一个LoadedModel和JevSession并确定性Dispose；成功Run是单事件commit，后续错误/取消不回滚先前行。CancelKeyPress覆盖Ctrl+C/Break并e.Cancel=true；Load、读取和Run共用token，finally解除handler，已派发callback与CTS关闭竞争只捕获ObjectDisposedException。

Windows x64 NativeAOT实测、完整目录/ZIP计量、实际Ctrl+Break取消证据及未验项见Task 9阶段记录（本地资料）。当前默认 JIT 构建需要 .NET 11；AOT无需单装.NET，仍依赖Windows基础组件；[支持矩阵](support-matrix.md)限定当前profile与RID。

Task9质量审查补充：模型路径要求实际handle可读且可seek，Windows NUL字符设备被ModelLoader在Length之前按IoError拒绝；Inspect未知bytes保持null，Load不创建mapping并归还预算。这个要求不施加给events输入，最终JIT/AOT只读非seek命名管道真实Ctrl+Break测试仍通过。修复后Runtime各94/94、CLI各54/54，最终归档与源码摘要见审查修复记录（本地资料）。
