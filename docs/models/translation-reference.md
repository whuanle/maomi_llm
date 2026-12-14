# Marian 英文→简体中文冻结契约（P6）

真实encoder-decoder模型的离线研究已运行。原生 C# 实现及实际验证见 translation-validation.md（本地资料）；以下保留研究冻结时的数学、资产和阈值，新 F32 开发导出另有 manifest。以 contract.md（本地资料）、contract.json（本地资料）、INDEX.json（本地资料） 为完整oracle索引；生产纯C# BCL，不使用Transformers、SentencePiece native、ONNX backend或GGML执行库。

## 固定来源、许可与文件

源 [Helsinki-NLP/opus-mt-en-zh](https://huggingface.co/Helsinki-NLP/opus-mt-en-zh/tree/408d9bc410a388e1d9aef112a2daba955b945255)，revision=`408d9bc410a388e1d9aef112a2daba955b945255`。模型卡/API声明Apache-2.0，固定通知为 `artifacts/model-research/translation/LICENSE.model-Apache-2.0.txt`，分发携带模型卡与来源。OPUS训练句权利未逐项认证。评估48条FLORES200 devtest为CC-BY-SA-4.0，8条自编boundary为CC0；保留dataset attribution与许可，不能把FLORES并作CC0。

| 资产 | 字节 | SHA-256 |
| --- | ---: | --- |
| `artifacts/models/opus-mt-en-zh/pytorch_model.bin` | 312,087,009 | `69a1d6ec829cee349360b3b677ac0aa99a7d88822d1a6578370029efffdca3f5` |
| `artifacts/models/opus-mt-en-zh/maomi-marian-en-zh-f16.gguf` | 159,865,952 | `a341c486ce21b26f81f62b5ec3223d00132ad08342e3119c6e6befb8ad335fbd` |
| `artifacts/models/opus-mt-en-zh/maomi-marian-en-zh-q8_0.gguf` | 87,377,792 | `5abeccb151d6778d8cb632367d038fc7b8d345af469a573833185afaf637a2b2` |

原权重SHA独立匹配HF LFS oid；config/vocab/SPM/charsmap源SHA和immutable URL见 asset-manifest.json（本地资料）。GGUFv3 architecture=`maomimarian`，profile=`maomi-marian`，`maomi.schema_version=1`、`maomi.marian.profile_version=1`、quantization_version=2，架构仅loweralnum。不能宣称llama.cpp可执行本自定义架构。冻结研究时 reader 能在默认 limits 解析 269 项 storage tensor；当前已实现 adapter 与原生执行，实际门见新的验证报告。Format 检查仍须与实际 Compute 结果区分。

269项=13 tokenizer tensor+256 canonical neural tensors；77,943,296个unique参数含两个pos表，外加65001个final-logit-bias值，tied aliases不能重复计量。parameters.json（本地资料）、gguf-manifest.json（本地资料） 是精确schema。97个矩阵用F16/Q8_0，其余bias/LN/pos均F32。所有权重storage回读与独立round/dequant逐值相同见 gguf-verification.json（本地资料）。冻结研究时未导出 F32；现已用固定 checkpoint 和原 F16 文件中的精确 F32 positions 生成独立 F32 开发文件，新 manifest 为 artifacts/translation/f32-development-manifest.json，旧 F16/Q8 文件和原 manifest 保持不变。

## 网络与cache

encoder6层、decoder6层、hidden512、heads8、headWidth64、FFN2048，batch1。源Linear矩阵[out,in]、每项有bias；GGUF维度反序但bytes不转置。`model.shared.weight[65001,512]` 被encoder embedding、decoder embedding和lm_head共用；GGUF省略三个别名，绑定到唯一canonical matrix，不解量化整矩阵。

input embedding乘√512，再加pos；无embedding LN。pos绝对sinusoidal、offset0，sin前256通道/cos后256通道，不交错；使用GGUF中两份512×512 F32表避免libm漂移。encoder位置0..S-1，decoder用cache length开始。初始decoder token=pad也用位置0。

Q=(XWqᵀ+bq)/√64，K=YWkᵀ+bk，V=YWvᵀ+bv；heads attention为softmax(QKᵀ+mask)，拼回原顺序，Wo+b。encoder双向；decoder causal；cross Q来自self residual LN后的decoder state，K/V来自最终encoder。LN是population variance、eps1e-5、**post-residual**。encoder为LN(x+SA)，再LN(a+W2*swish(W1*a+b1)+b2)；decoder为LN(x+causalSA)，LN(a+crossAttn)，LN(b+FFNswish)。无额外stack-final LN，无dropout/layerdrop。swish(x)=x*sigmoid(x)。最终logits=hidden×sharedᵀ+`final_logits_bias`，它非零（约-8.3862..8.7246），不能听从旧config的add_bias_logits=false而丢弃。

每decoder层self K/V=[1,8,T,64]逐步append，cross K/V=[1,8,S,64]仅算一次。cache长度包含start token；不能因start ID=pad而mask它。encoder/cross mask排除source padding，保留prefix/EOS。新句重新清空cache；运行取消不发布半句或留下旧句cache。公开Run一次返回完整句，先采用该边界而不增加stateful partial-generation API。

## 精确SentencePiece与生成

source.spm、target.spm均Unigram32000；SPM local IDs和joint65001 model IDs不同，必须piece→joint lookup；未知piece→modelUNK1。SPM unk/bos/eos=0/1/2，modelUNK=1、EOS=0、PAD/start=65000。包装固定 `>>cmn_Hans<< `+text，prefix modelID5，然后EOS；特殊token `<unk>`、`</s>`、`<pad>`和 `>>.+<<` regex行为完整跟随固定MarianTokenizer4.49.0 wrapper。不调用额外Moses normalize，不擅改输入语言标记处理。

normalizer用原始237,538B nmt_nfkc Darts charsmap，不是.NET FormKC。首uint32LE trieBytes，随后uint32 units，最后NUL终止UTF8 replacements；offset=(u>>10)<<((u&0x200)>>6)，label=u&0x800000ff，leaf=u&0x100，value=u&0x7fffffff。从offset(units0)开始逐byte XOR traversing，记录最长匹配，失败复制一个合法scalar；读取前校验node/offset/UTF8边界。按原SentencePiece whitespace阶段去leading mapped ASCII空格、加dummy ▁、压重复ASCII空格、空格转▁、去trailing ▁。不lowercase、不丢标点。非法surrogate拒绝。

Unigram在Unicode scalar边界构建lattice，NORMAL piece按prefix-trie匹配；max-sum DP使用**F32 scores与严格大于**，starts升序、ends升序，平局保留先候选；没有known单scalar piece时才加unknown edge，score=minNORMAL-10；相邻unknown surface合并后再joint lookup。无bytefallback、sampling或BPE。完整伪数学与可执行独立oracle为 portable_tokenizer.py（本地资料），224,679个charsmap规则、66个整句边界均通过本机SentencePiece0.2.0及MarianTokenizer完整IDs校验。

tokenizer GGUF用I8 UTF8 blobs与I32 N+1 offsets；model tokens65001、source/target各32000，source/target scores F32、types I8、model_ids I32，charsmap I8。校验offset单调、首0尾blobLength、strict UTF8、piece types {1,2,3}与各ID范围；不得为了JSON metadata大数组提高默认reader limits。允许Load在预留model constant额度后构建一次有界primitive trie，读model时不复制神经矩阵。

source含prefix和EOS总长≤512，超限明确 `InputLimitExceeded`，不截断。拟定额外资源边界：输入UTF8≤65,536B、normalizer输出≤262,144B，逐scalar计数，超限拒绝；这是运行时保护而非模型额外上下文。max_new_tokens=160（含最终EOS），decoder总长≤161；最后许可步强制EOS。每步只算当前input token，抑制PAD65000，argmax平局取最小ID，EOS0终止。无beam/sampling/repetition penalty。输出按joint字符串拼接，跳过{65000,0,1}、▁→空格、去一个initial dummy space，不额外punctuation cleanup。全部168份F32/F16/Q8输出已验证此detokenizer公式。

拟公开 `LoadedModel.CreateTranslationSession()`，`TranslationSession.Run(string,CancellationToken)`；`TranslationResult` 含Text、只读GeneratedTokenIds、InputTokenCount、GeneratedTokenCount、`ForcedEos`，不隐藏长度停止。一次完整Run后cache可复用分配但长度归零；遵守ModelSession排他、取消、关闭和结果快照规则。

## 参考质量与回退

reference-fixture.json（本地资料） 及小端f32文件冻结embedding+pos、encoder layer0/final、first hidden/logits与second cached logits；cached/full第二步max差1.1444091796875e-5。Hello输入ID=`[5,3828,2,431,50,0]`；first raw top1=8、logit10.667970657348633；完整greedy含start=`[65000,8,4402,2072,873,13356,0]`，输出`世间之旅`。这是已知模型误译，parity应如实保留，不能包装成正确翻译。

evaluation-corpus.jsonl（本地资料） SHA=`d9bbf4fefea253612c5d79a573ea5db5f3b9ead04b48e5340e4d1489cf3822e2`；48条FLORES和8条boundary分别报告。SacreBLEU2.5.1、Chinese tokenizer、chrF charorder6/beta2；F32 BLEU31.95126359、chrF30.40878342、boundary7/8；F16 BLEU32.04396070、chrF30.46350015、sequence55/56、boundary7/8；Q8 BLEU32.02897196、chrF30.47689450、sequence45/56、boundary7/8。所有baseline都损坏email `support@example.com`；数字/TCP/OpenAI literal check通过不代表姓名中文译法认证。

acceptance-thresholds.json（本地资料） 在推理前冻结：F32 tokenizer IDs/完整greedy必须100%一致、encoder/first-logits maxabs≤.003；F16相对F32 BLEU与chrF下降各≤1、sequence agreement≥90%、boundary无新增失败；Q8下降各≤2、agreement≥70%、boundary无新增失败。packed C#执行仍须同样门槛，不能以离线模拟通过代替。已有F16/Q8参考使用F32累加/activation、rounded/dequantized权重，不是native half arithmetic。

发布默认先通过F16；Q8任一质量门失败回退F16，F16若失败回退本地F32开发profile且阻止F16发布；F32 parity若失败即阻止本模型Compute支持。保留email和Hello缺陷的可见说明；不得通过删除样本、加入输入特判、改变解码参数或放宽阈值“修正”验收。

KV F32 payload公式=24576×(S+T)B，S512/T160约16.52MB；encoder状态1MiB、FFN4MiB、attention scores8MiB、logits260004B。建议保守session reserve96MiB，仅为待校准策略；文件映射+tokenizer常量+workspace+process runtime overhead分别计量。1GiB部署目标和并发/长跑只由P7实际OS测量证明，本文不填容量通过。

```powershell
Get-FileHash artifacts/models/opus-mt-en-zh/maomi-marian-en-zh-f16.gguf -Algorithm SHA256
Get-FileHash artifacts/models/opus-mt-en-zh/maomi-marian-en-zh-q8_0.gguf -Algorithm SHA256
& artifacts/model-research/translation/venv/Scripts/python.exe artifacts/model-research/translation/verify_gguf.py
& artifacts/model-research/translation/venv/Scripts/python.exe artifacts/model-research/translation/verify_detokenizer.py
# P6新增suite后执行；当前未实现：
dotnet run --project tests/Maomi.LLM.RealModel.Tests -c Release -- --suite translation --assets artifacts/model-research --models artifacts/models
```

不要重下载模型。先复核SHA；新增F32开发导出只能使用本地固定checkpoint。实施文件、oracle封装与JEV回归命令见 P4–P6计划（本地资料）。
