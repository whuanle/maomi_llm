# 帮助中心示例复跑核对

对照独立站点文档仓库 `zh/maomi_runtime/examples/EmbeddingDemo.cs` 和 `HybridSearch.cs` 在本地 .NET 11 默认路径生成的结果。保留原始历史文件，检查脚本仅读取已有输出。完整摘要、每个模型和方向的命中与差异见[核对结果](result.txt)。

| 核对范围 | 结果 |
|---|---|
| `embedding-scores.tsv` 与 `embedding-search-20261222.json` | 12 模型 × 4 个语言方向 × 20 问 × 8 段，共 7,680 行。模型、语言、文本、预期 ID、候选 ID、相似度字符串和行顺序完全一致。 |
| 与中英站点 `embedding-beta3.json` | 按原候选 ID 对齐后，逐项分数和排序一致。960 个排名均无首位并列。遵循原示例的严格首位规则，同分不算命中。 |
| `search-results.json` 与 `search-zh-20261222.json` | 文件逐字节相同。8 段、20 条有答案问题和 3 条无答案问题。 |
| 与中英站点 `search-zh-beta3.json` | 全部 23 条的文本、目标、分词、两路分数、融合排名和错误码优先列表一致。旧版计时和环境字段不参与比对。 |

| 方法 | 首位 /20 | 前三 /20 | 库外返回 /3 |
|---|---:|---:|---:|
| BM25 | 13 | 15 | 0 |
| 中文 BGE | 14 | 18 | 3 |
| RRF | 14 | 18 | 3 |
| 错误码优先 | 16 | 18 | 2 |

在本目录执行，Python 3.10 及以上，只用标准库。

```powershell
python check.py G:/embed-lab F:/workspace/maomi-docs/docs
```

此处只验证两个原始示例的检索输出。不能由得分一致推断向量字节一致，也不能将旧版耗时用于当前实现。显式快速路径与旧索引需另看[分级复核](../graded/README.md)和[下游检索](../downstream/README.md)。

## 教程新增代码

另取中英文 `01-download.md` 的 `LoadPacked` 片段，以及 `05-search.md` 中替换 `HybridSearch.cs` 的批处理片段，用本地 `HybridSearch` 所引用的程序集编译。两个 .NET 11 Release 项目均为零警告、零错误。前者复用本机已下载权重，打印 512。后者运行 `--offline`，8 段各得 512 维，`E403` 的 BGE 首位为 `token`（0.351810），RRF 首位为 `scope`（0.032522）。“上个月花了多少钱”的 BGE 首位是 `billing`（0.558158）。中英文两份 C# 和 PowerShell 代码逐段一致。HTTP 片段通过 PowerShell 语法解析，接口回环见 [Web 测试](../web.md)。
