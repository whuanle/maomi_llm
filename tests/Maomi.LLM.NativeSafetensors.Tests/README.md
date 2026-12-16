# 原始 Safetensors 推理对照

将环境变量 `MAOMI_MODEL_ROOT` 指向包含模型 ID 子目录的本地模型库，在 IDE 中运行本项目。测试只读本地文件。每个子目录需要[模型清单](../../src/Maomi.LLM.Models/catalog.json)指定版本的原始文件，以及下面列出的对照文件和配套配置。运行正式应用时只需原始文件。

| 模型 | 对照文件在各模型目录下的相对路径 |
| --- | --- |
| JevEmbed KaLM Mini、Qwen3 0.6B | `maomi/jevembed-f32.gguf` |
| Hy-MT3 | `maomi-hunyuan-bf16/model.safetensors` |
| IndexTranslate | `maomi-indextranslate-bf16/reference-v2-standalone-config/model.safetensors` |
| PLaMo | `maomi-plamo-bf16/reference-v2-contextual-decoder/model.safetensors` |
| SMALL-100 | `maomi-m2m100-f32/model.safetensors` |

两个向量模型分别比较 4 条输入，检查维数、最大绝对误差和归一化向量点积。四个翻译模型分别比较 3 条输入，要求完整生成词元 ID 和译文相同。结果只覆盖这组样例。

## 辅助数据来源

原生推理直接映射上游权重。模型包中的少量常量取自同版本对照文件，保留原来的分词和归一化规则。更新模型版本时同时核对以下内容。

- `RotaryFrequencies.cs` 保存参考实现生成的 FP32 逆频率，取自对应 `maomi.rope.*inv_freq`，按 9 位有效数字记录。PLaMo 的全局缩放系数来自全局余弦表的首元素。运行时按位置生成 sin/cos 表。
- 混元与 IndexTranslate 共用两份参考分词器中一致的 `patterns` 字段，保存在 `unicode-categories.json`。IndexTranslate 的 `case.json` 和 `nfc.json` 保留大小写映射、组合类次序、分解和组合规则。合并顺序和全部额外词元从上游分词器与配置读取。
- 混元和 PLaMo 的 `prompt.json` 只保留 `maomi.prompt_profile_json` 中推理需要的语言和提示字段。SMALL-100 的 `specials.json` 对应 `maomi.tokenizer.specials_json`。这些 JSON 以 UTF-8 紧凑格式保存。
