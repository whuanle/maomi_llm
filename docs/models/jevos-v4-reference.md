# JevOS v4 Q8_0 专属运行协议

`Maomi.LLM.Runtime.Jev.JevOS` 是独立模型系列包，仅依赖 `Maomi.LLM.Runtime`。本协议的来源与验收入口见 实施计划（本地资料）。当前模型权重、tokenizer 与输入协议固定；读取成功、数值正确、模型任务质量、性能和发布验证分别记录。

## 系列边界

| 包 | 所属模型 / 算法 | 本次范围 |
| --- | --- | --- |
| `Maomi.LLM.Runtime.Jev` | 微型 I8 事件递归模型 | 原 API/状态链/500 条参考保持独立 |
| `Maomi.LLM.Runtime.Jev.JevOS` | JevOS v4 Q8_0，Llama 目录，专属维度和 MiniCPM5 tokenizer | 本次实现 |
| `Maomi.LLM.Runtime.Jev.JevEmbed.Qwen2` | KaLM 基于 Qwen2 的非因果 embedding | 后续独立包；本次没有创建空包或声明支持 |
| `Maomi.LLM.Runtime.Jev.JevEmbed.Qwen3` | Qwen3 embedding / 不同 QK/head 配置 | 后续独立包；本次没有创建空包或声明支持 |

每个系列自行拥有 profile、tensor/schema 校验、输入编码、session、executor、result、质量门和 ben；禁止在事件 JEV 中增加 `if modelKind` 分支。Core 只提供容器/格式、预算、映射/lease、会话门、调度与通用算子，不出现 JevOS 业务字段、默认模型注册或 tokenizer 特判。宿主显式注册所选系列；Core 目前按 `general.architecture` 选择 adapter，多个同为 `llama` 的不兼容系列使用各自显式 loader，不靠自动扫描或宽松 fallback。

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Jev.JevOS;

var loader = new ModelLoader(JevOsRuntime.CreateEngineOptions(),
    adapters: new ModelAdapterRegistry(JevOsRuntime.Adapter));
using var scheduler = loader.CpuScheduler;
using var model = loader.Load(@"G:\models\maomi-bench\jevos-v4\jevos-v4-q8_0.gguf");
using var session = model.CreateJevOsSession();
JevOsResult result = session.Run("My parcel has not arrived.", "Is this about delivery?");
Console.WriteLine(result.YesProbability);
```

## 固定资产与目录

- HF `feder-cr/jev@95575aec49b6e90a30c94fef3d59b315dd060780`，文件 `jevos-v4-q8_0.gguf`：**942,872,288B**，SHA256 `7fbb74c20533447d9d01a6642315badf112229551eb48192ff7047e64e5cc76c`。有效权重 **937,740,288B**，不是解量化后 F32 内存。
- metadata/directory 保守账本 **72,545,658B**。模块的 `CreateEngineOptions()` 是显式宿主配置：128MiB metadata、2GiB controlled bytes、最多 4 个 session；不修改 Core 默认策略。
- `general.architecture=llama`、basename `jevos`、version `v4`、`jev.prompt_version=binary`、quantization version2、file type7。未知 `llama.*` 配置拒绝。17 blocks、hidden1536、FFN4608、Q heads16、KV heads2、head width128、context metadata131072、词表130560。**Q heads × head width=2048，不能用 hidden/head count 推算 head width。**
- RoPE base5000000、dimension128，RMS epsilon1e-6。没有实现 rope scaling、滑动窗口或其他 attention 配置。
- tokenizer.json SHA256 `3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81`；GGUF 是运行时唯一输入，不需要该 JSON 文件；JSON 仅用于开发期独立参考。

profile 使用 schema 顺序绑定，不依赖目录顺序：

| slot | tensor | GGUF ne 顺序 / 类型 |
| --- | --- | --- |
| 0 | `token_embd.weight` | `[1536,130560]` / Q8_0 |
| 1 | `output_norm.weight` | `[1536]` / F32 |
| 2 | `output.weight` | `[1536,130560]` / Q8_0 |
| `3+9*l` | `blk.l.attn_norm.weight` | `[1536]` / F32 |
| `4+9*l` | `blk.l.attn_q.weight` | `[1536,2048]` / Q8_0 |
| `5+9*l` | `blk.l.attn_k.weight` | `[1536,256]` / Q8_0 |
| `6+9*l` | `blk.l.attn_v.weight` | `[1536,256]` / Q8_0 |
| `7+9*l` | `blk.l.attn_output.weight` | `[2048,1536]` / Q8_0 |
| `8+9*l` | `blk.l.ffn_norm.weight` | `[1536]` / F32 |
| `9+9*l` | `blk.l.ffn_gate.weight` | `[1536,4608]` / Q8_0 |
| `10+9*l` | `blk.l.ffn_up.weight` | `[1536,4608]` / Q8_0 |
| `11+9*l` | `blk.l.ffn_down.weight` | `[4608,1536]` / Q8_0 |

`l=0..16`，共156项，不接受额外/缺失/形状或存储类型不同的 tensor。维度0连续，矩阵按 `[out,in]` 计算。Q4_K/Q6_K 版本、其他 Llama、事件 JEV、两款 JevEmbed 均不属于此 profile。profile 校验不是文件签名验证；验收与 ben 会单独核对完整 checkpoint SHA，生产 schema 本身允许同一封闭协议下的权重数据。

## Tokenizer 与 prompt

GGUF gpt2 byte-BPE / MiniCPM5 pretokenizer：先按 Unicode 数字每1–3个分组，再执行冻结 splitter；GPT2 bytes-to-unicode 后按 merge rank 合并。类别表固定为 llama.cpp b11239，避免运行宿主 Unicode 数据变更。type3/4 的 special token 以最长匹配识别；不进行 Unicode 归一化、替换字符或静默截断。

运行时校验三个序列摘要：string 以每项 `uint32LE(UTF8Length) + UTF8` 编码，token type 每项为 `int32LE`。

| 元数据 | 项数 | SHA256 |
| --- | ---: | --- |
| tokenizer.ggml.tokens | 130560 | `89968536fc5c846dad2c596fcbbcdbcbe66c186327b37aa7e98e6c26d5a8c1eb` |
| tokenizer.ggml.merges | 129794 | `6cc598318504a0bb5d89a71b9e15b50a7f29622e1b88ddedcfb8b4fdc6bf3a03` |
| tokenizer.ggml.token_type | 130560 | `22e1186fdb7ce7868130cc7d1044cdee606f08921e04f69c248ee3336c3e73a4` |

BOS=`<s>`/0，EOS=1，答案 `0`/37、`1`/38。`TokenizePrompt` 返回 caller-owned IDs；`addBos=false` 时只识别输入中的 literal BOS，不额外注入。`RunTokens` 是完整 prompt token 输入，不接收 hidden/KV state。

`Run(evidence,question)` 采用 [上游固定 prompt](https://github.com/feder-cr/jev/blob/f764b70be2fc7d1ac9ef0cfddc5ccc0a41db7965/src/prompt.hpp)：

```text
<s><evidence>
{Python whitespace strip 的 evidence}
</evidence>

Question: {strip 后的 question}
Answer:
```

byte 限制包括封装前输入和模板开销，最多32768 UTF-8字节；完整 prompt 最多512 tokens，少于 checkpoint 标注的131072上下文。先做常数时间长度拒绝，再有界严格 UTF-16/UTF-8 校验。超限拒绝，不截断。便捷 evidence API 拒绝含任意大小写 `</evidence>` 的字符串；上游通用 JSON state 序列化与 HTTP wire API 不在首版范围。底层 `RunPrompt` 允许调用者显式提供完整 prompt，不是安全隔离接口。

## 数学与内存

embedding 只读取实际 token 行，每个 Q8_0 block 为 fp16 scale + 32 个 signed int8，按官方 GGML 规则精确扩为 F32。dense 参数始终以只读 Q8 映射保存；每次最多解码 **16×4608 F32 / 294,912B** 的固定 tile，复用于本次 prefix 的 Core F32 GEMM，不缓存整个 row bank、tensor 或模型的 F32 副本。

每层为 RMSNorm → Q/K/V → RoPE → 因果 GQA attention → output projection + residual → RMSNorm → `SiLU(gate) * up` → down projection + residual。每8个 query heads共用1个KV head，不复制扩展KV。GGUF Q/K weight 的行已经按 GGML 相邻维配对排列；RoPE 在 `(2i,2i+1)` 上旋转，角度为 `position / base^(i/64)`，不是对 GGUF 再做一次 HF permutation。Q/K/V 输入 time-major，attention 借用 head-major `[heads,time,128]`，因果 keys≤query position，scale=`1/sqrt(128)`。

RMS 与稳定非线性采用标量计算；Core Attention 使用 F32 存储及 double reductions；projection 由 Core 的实际 prepared dispatch 选择 Scalar 或 AVX2/FMA。报告分别记录请求 ISA、选中 ISA 与这套实际 arithmetic，不能将整个模型称为“全 AVX2”。这套 Q8→F32 运算与 llama.cpp 默认 Q8 activation integer dot 的算术不同，外部引擎结果另行比较。

最终只对末 token 归一化，然后读取 head 的37/38两行；`P(yes)=softmax([logit0,logit1])[1]`，按稳定 sigmoid 差值计算。实际发布权重的 row37 全零，但实现不硬编码 `logit0=0`。不生成答案文本，也不构造130560项词表logits。

每个 session 只有一个 Core lease-owned arena：**47,482,880B payload**（prefix scratch、attention scratch、tile），profile另计16MiB request/对象/对齐余量。常量预留96MiB，包含 tokenizer 索引与小型 norm/RoPE；索引开发实测约8.3MB，不等于全模型RAM。所有 tensor/constants/workspace 只在同步借用回调内使用，不获取裸 mapping/constants getter。

`ModelSession` 基类负责最终 lease 释放和 gate：同会话同步排他，重入/并发返回SessionBusy；不同会话独立arena；关闭模型后旧session可用，新session拒绝。没有跨请求持久KV/cache，失败/取消的 scratch 可覆盖，下次运行重新写入；只有最终取消/finite检查成功后才发布 owned result。optional diagnostics复制embedding首/末token、block0首/末token、末token finalnorm五项只读快照，保留它们的长期内存由调用方承担。

`Choose` 对每个candidate独立询问二元问题，P(yes)归一化；首个最大项获胜，confidence按uniform→peak缩放。`Score` 对每个level≥k询问，PAV校正非单调threshold后作相邻差分，输出期望level与上游confidence。`JevOsChoiceResult.FromBinaryProbabilities`、`JevOsScoreResult.FromThresholdProbabilities` 允许宿主合并自行分批执行的二元结果，只处理有界的有限[0,1]概率，不会向模型注入状态。其公式固定于上游同commit的 `choice.hpp` / `score.hpp`。

## 独立验收

`tools/jevos-reference/freeze.py` 用官方 `gguf==0.19.0` reader/dequant + PyTorch F32 CPU，独立实现该前向，不导入 Runtime。固定门在 C# 首次执行之前写入计划：embedding abs≤1e-6；block0/finalnorm abs≤.003且cosine≥.99999；binary logit abs≤.01，概率abs≤.002，冻结分类一致。原始60项决策语料展开为156个二元问题，另有5个数值/特殊输入探针，共161项；不删失败样本、不改原truth。choice/score最终分布另有真实公开session门、独立NumPy参考及PAV/tie数学边界门。

Tokenizer原HF参考与上游3054条token摘要完全一致，运行时范围内生成3064条fixtures；C#另验512 tokens、超限/Unicode/取消等，当前3080项检查通过。Tokenizer双审与完整模型规格/质量审查分别记录，不将 tokenizer 通过替代整模型质量。

运行命令及最终资格、性能、包消费者证据见后续 `docs/benchmarks/jevos-v4.md`，实际产物须绑定对应Core/module DLL摘要；共享Core后续变更不会自动继承该资格。上游OpenVINO INT8和llama.cpp分别是不同arithmetic的外部对照，不被当作Maomi backend。所有上游协议/tokenizer MIT版权通知随新包分发。
