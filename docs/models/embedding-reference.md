# MiniLM embedding 冻结实现契约（P4，F32/F16/Q8_0 已实现）

2026-12-13 更新。本页记录原 GGUF 验证契约。下表的原始 ONNX 文件现在也可通过 [Maomi.LLM.Runtime.Onnx](../../src/Maomi.LLM.Runtime.Onnx/README.md) 直接运行。该入口返回词元隐藏状态，实测报告（本地资料）包含池化后与 Safetensors 的对照。

本文冻结真实模型的来源、推理边界和验收门槛。Package D 实现纯 C# F32 六层推理；D2 扩展实际 F16/标准 Q8_0 并通过下述质量门槛。独立 D2 包复核由协调方继续，Q4 尚未启用。实际数据见 embedding-validation.md（本地资料）。完整离线研究为 embedding-ocr-contract.md（本地资料） 和 机器合同（本地资料）。生产仅使用 C# BCL 从 GGUF 执行；Python、HF tokenizers、ONNX 和 ONNX Runtime 仅是离线 oracle。

## 固定资产与许可

源仓库 [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)，revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`。模型卡/API 声明 Apache-2.0；该 revision 无独立 LICENSE，分发须携带固定模型卡、来源和 Apache 通知。未声称完成训练集逐项许可审计。download-manifest.json（本地资料） 保存不可变 URL 和全部 tokenizer/config 摘要。

| 资产 | 字节 | SHA-256 |
| --- | ---: | --- |
| `artifacts/models/embedding/model.safetensors` | 90,868,376 | `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db` |
| 独立参考 `artifacts/models/embedding/onnx/model.onnx` | 90,405,214 | `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452` |
| `artifacts/models/gguf/minilm-l6-v2-f32.gguf` | 91,317,984 | `a479633e1b70d61f6cecc720542e0e7aeaa4c7dae021c526a7be855223d6b62f` |

GGUFv3 architecture=`maomibert`，profile=`maomi.minilm-l6-v2.f32.v1`，原布局 F32；架构名只能是小写字母和数字。实际导出未写 `maomi.schema_version`，本 profile 校验器应以精确 profile、`maomi.bert_config`、`maomi.tokenizer_rules`、`maomi.tensor_map`、`maomi.source_sha256` 和 tensor schema 绑定 v1；不能因套用 JEV/Marian 的 metadata 规则而拒绝这份冻结资产。任何未来 schema 更改需新 profile，不能静默改变此文件。103 个浮点数组及整数常量的 GGUF 回读证据见 gguf-roundtrip-verification.json（本地资料），源→短 tensor 名映射见 minilm-l6-v2-tensor-map.json（本地资料）。

## 输入、tokenizer 与返回值

batch=1；384 维输出；最多 **256 个总 token（含 CLS/SEP）**。固定 `sentence_bert_config.json` 的 256 优先于 tokenizer.json 的旧 fixed padding128 及 tokenizer_config 的512；关闭序列化 padding，普通单句不补 PAD。WordPiece 内容最多254；默认超出时保留前254并返回 `EmbeddingResult.Truncated=true`、实际 `TokenCount=256`；严格模式以 `EngineError.InputLimitExceeded` 拒绝。不得静默截断。空句也编码 CLS、SEP。

运行边界另限定输入 UTF8 不超过65,536B，正规化结果不超过262,144B；这两个值是当前实现的资源保护上限，不是模型训练上下文。使用逐 scalar UTF8 计数和有界目标缓冲，先拒绝非法 surrogate 与超过资源上限的文本；不先创建任意大 UTF8 数组。所有冻结样本在这些上限内。

词表取 GGUF `tokenizer.ggml.tokens`，30522项；PAD=0、UNK=100、CLS=101、SEP=102、MASK=103。特殊 token 在 ordinary normalization 前精确识别。普通文本：移除 U+0000/U+FFFD 和 Cc/Cf（保留 TAB/LF/CR）；空白→空格；分离中文 Unicode scalar；lowercase=true，NFD 去 Mn；按空白、ASCII 标点范围33–47/58–64/91–96/123–126和 Unicode P 类拆词。中文范围固定为4E00–9FFF、3400–4DBF、20000–2A6DF、2A700–2B73F、2B740–2B81F、2B820–2CEAF、F900–FAFF、2F800–2FA1F。不能按 UTF16 code unit 判断扩展汉字。

最长匹配 WordPiece，续片前缀 `##`；单词超100个 Unicode 字符或任一段无法匹配，整个词输出一个 UNK。单序列 type IDs 全0。截断后保留 SEP；用一个额外 token 探测是否真有截断，而不是把恰好254内容 token 误报截断。

当前 SDK 为 `LoadedModel.CreateEmbeddingSession(EmbeddingSessionOptions?)` 和 `EmbeddingSession.Run(string,CancellationToken)`。结果含只读384维向量、TokenCount、Truncated，复制到 caller-owned 不可变快照；不得返回 arena span。取消、异常不污染下次 Run；沿用 ModelSession 的排他/Dispose 语义。

## 数学与布局

6层 BERT encoder；hidden384、heads12、headWidth32、FFN1536、typeVocab2、learnedPositions512。源矩阵 `[out,in]`，GGUF dimensions 是反序 `[in,out]`，物理 bytes 保持 row-major。embedding=word+position+type，再 LayerNorm eps1e-12。

每层为 Q/K/V affine；attention=softmax(QKᵀ/√32+keyMask)，按 keys 归一；合并 heads、输出 affine、residual+LN；FFN affine→**erf GELU** `0.5*x*(1+erf(x/sqrt(2)))`→affine→residual+LN。不得替换为 tanh GELU、pre-LN 或额外 pooler；推理无 dropout。BCL 若没有可用 erf，采用已给误差界并通过 oracle 的有理近似，不能无验收声称“exact”；以真实 erf oracle 的输出误差门槛验收。

最终 hidden 按 attention mask 平均，**包含 CLS/SEP**；分母 floor1e-9，再 L2 normalize（norm floor1e-12）。单句当前无 padding，所有已产生 token 都是有效 key，包含输入文本中的字面 `[PAD]`（ID0）；不能用 ID!=0 推导 mask。共享 attention kernel 的全 mask 防御分支产生零输出；该分支不替代正常 CLS/SEP 规则。

## 独立参考与预冻结阈值

reference.json（本地资料）、reference.npz（本地资料） 及 raw manifest（本地资料） 有精确 token/mask/type IDs、final hidden、句向量；raw 为小端 F32/int64，不要求 Runtime 读 NPZ。样本含空句、特殊 token、accent、中文、英文及截断。独立 NumPy 实现保留 hello world 六层输出，final hidden 对 HF ONNX 最大绝对差 `1.430511474609375e-6`。

acceptance-preregistered.json（本地资料） 在评分前冻结，数据集 SHA=`d6fef89b687641de3659aaac6a37b5b39ffc1bd51361b6c2c94004f16251e68f`：

| 存储 | 每个向量最小 cosine | 其它门槛 |
| --- | ---: | --- |
| F32 | .99999 | token IDs 完全一致；每分量 abs≤1e-4；hidden abs≤.001 |
| F16 | .999 | Recall@1 相对 F32 下降0 |
| Q8_0 | .995 | Recall@1 下降≤.05 |
| Q4_0 | .98 | Recall@1 下降≤.10 |

F32 导出、实际 C# 六层推理、JIT/portable NativeAOT parity 与检索 smoke 已通过。31 条样本的 JIT Scalar/Auto/AVX2无FMA/AVX2有FMA 共124次向量全部通过；最差分量 abs=5.224719643592834e-7，hidden abs=6.258487701416016e-6，最低 cosine=.9999999999981859。12个英文查询完整排序不变。D2 实际 F16 最低 cosine 约 .99999957644，Q8_0 约 .9995505513；二者 Recall@1 下降0。F16 全排序不变，Q8_0 有2/12全排序变化，按原合同只以 cosine 和 Recall@1 作为量化门槛。Q4 数字仍是目标。12文档/12查询是自编英文 retrieval smoke，Recall@1/@3/@5=1；它不是公开 benchmark，中文 tokenizer 能解析不代表中文或多语义检索质量。

## D2 精度与维护工具

F16 profile=`maomi.minilm-l6-v2.f16.v1`，Q8 profile=`maomi.minilm-l6-v2.q8_0.v1`。两者 schema_version=UInt32 1；config/tokenizer/vocab/整数 IDs 和 F32 完全相同。40个 rank2 学习矩阵（包含全部 embedding 和未执行的 pooler）使用对应精度；63个 rank1 bias/LayerNorm 保持 F32。Q8_0 采用标准32值/34B块、maxabs/127、nearest-away-from-zero、fp16 scale，general.quantization_version=UInt32 2。未知精度仍拒绝；已知 profile 的类型/shape/策略不匹配为 InvalidModelSchema；不受支持的量化版本保持 UnsupportedQuantizationVersion。

C# 对 F32 才使用 MemoryMarshal float view；F16/Q8 投影进入已有 EncodedMatrixView/Gemm，保留4行/64输出分块和 CancellationToken。Embedding 只访问选中384维行并用32 float scratch逐块解码。没有整张量/整模型解量化副本或 cache，arena/session reservation不变。

离线维护入口、固定来源和依赖锁见 [MINILM-OFFLINE.md](../../tools/model-export/MINILM-OFFLINE.md)；新增独立固定清单见 [minilm-packed-assets.json](../../tools/model-export/minilm-packed-assets.json)。原 F32 GGUF、原六模型清单、原342文件 inventory和全部原始参考保持不变。导出回读103张量/22,713,216元素及708,816个Q8块零差异，第二目录重复导出SHA一致。速度与资源数据以 D2报告（本地资料） 为准，精度支持本身不意味着加速。

## 实施与复核入口

P4–P6计划（本地资料） 的 P4 包负责 adapter、共享 float/norm/softmax/GELU/attention、WordPiece、流式层缓冲及质量 runner。资源预留使用 profile 的固定最大 shape，不能复制全部权重或逐层保留全部 activation。实现使用 T256 attention 行 scratch1024B；固定arena payload7,867,904B，含对齐物理数组7,867,967B，会话ledger预留24,645,439B（包括headers和16MiB正规化瞬时上限）。所有层复用同一工作区，词表索引在resident admission后建立一次。512MiB 进程目标、实际并发数、时延和 OS/RSS 必须由 P7 测量，不在此填“通过”。

```powershell
Get-FileHash artifacts/models/gguf/minilm-l6-v2-f32.gguf -Algorithm SHA256
& artifacts/model-research/venv/Scripts/python.exe artifacts/model-research/verify_exports.py
# 实际执行过的质量命令；默认64MiB不足以加载此模型，runner显式设置512MiB预算。
dotnet run --project tests/Maomi.LLM.RealModel.Tests -c Release -- --suite embedding --assets artifacts/model-research --models artifacts/models
```

D2 的 F16/标准 Q8_0 独立读回、实际 C# 质量与 portable win-x64 NativeAOT 质量均已通过；Q4、AVX2专用NativeAOT、平台/长期/P7验证仍待完成，OCR/Marian按各自包继续。Portable win-x64 NativeAOT 三种精度均实际选择Scalar（每种请求Scalar/Auto各31条），未冒称其执行AVX2。新增12个边界tokenizer golden由固定本地HF tokenizers0.23.3生成，稳定脚本为 `tools/generate_embedding_tokenizer_goldens.py`，不修改原31条/历史资产。D2时序数据仅作探索：JIT阶层、固定顺序及已知外部编译/测试干扰使其不能支持量化加速或默认精度结论；P7另做受控测量。


2026-12-08 模块迁移：Core默认空注册；模型由独立模块显式组合，factory为对应包extension。[当前模块/API契约](../runtime-modules.md)。旧阶段结果与路径保留为历史证据。
