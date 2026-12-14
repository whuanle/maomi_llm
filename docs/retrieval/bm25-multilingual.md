# BM25 英文、专业术语与中英混合

`new Bm25Index()` 默认使用 `Bm25MultilingualTokenizer`。中文沿用内置词频词典与业务词典；英文增加词形处理，软件/AI/运维/数据术语可保留符号并使用显式别名。全程为 C# / BCL，不调用 Embedding 或其他模型。

## 默认处理

| 输入 | 处理与检索能力 |
|---|---|
| `servers running queries` | 保留英文原词，并生成与 `server/run/query` 可匹配的词干项 |
| `Server’s` | 统一弯引号，去掉英文所有格后缀；保留 `server` |
| `C++`、`C#`、`.NET` | 保留带符号词项，不把它们都变成 `c` 或丢掉开头的点 |
| `HTTP/2`、`GPT-4o`、`Node.js` | 保留完整术语，同时按配置补充标识符组成部分 |
| `GetHTTPResponse`、`client_id` | 默认补充 `get/http/response`、`client/id`，完整标识符仍保留 |
| `OAuth2认证`、`Kubernetes部署` | 英文/数字部分与中文分别可检索；可用业务词典固定完整混合词 |
| `K8s` / `Kubernetes` | 通过内置显式别名映射到同一术语 |
| `RAG` / `检索增强生成` | 通过内置显式中英文别名映射到同一术语 |

英文按自然词界切分，不依赖一个大型英文词频语料库。后缀规则采用[公开的原始 Porter 算法](https://snowballstem.org/algorithms/porter/stemmer.html)，保留原词，再增加 `@stem:` 检索词项；另处理少量不规则变化，如 `indices/index`、`matrices/matrix`。它是检索词形归一化，不是完整的英文词义还原或语法分析。

配置中已知的专业词、带数字/符号的代码，不执行通用英文词干处理，避免把 `Redis`、`Kubernetes` 等词截断。英文词干只对 2–64 位 ASCII 字母词运行；一般 Unicode 字母仍保留规范化的原词。大写缩写、产品名、版本号和术语的真实含义通过词典定义，不凭词形猜测。

## 内置软件／AI／运维／数据术语

当前维护 **79 个标准术语**及其显式别名，数据在 [technical-terms.tsv](../../src/Maomi.LLM.Runtime.BM25/BM25/Resources/technical-terms.tsv)。它覆盖少量常见名称，不是所有领域的完整专业词库。例如：

- 软件：`C++/CPP`、`C#/CSharp`、`.NET/dotnet`、`Node.js/nodejs`、`API`、`OAuth2`、`gRPC`。
- AI：`LLM/大语言模型`、`RAG/检索增强生成`、`Embedding model/嵌入模型`、`Reranker/重排模型`、`向量数据库`。
- 运维：`Kubernetes/K8s`、`OpenTelemetry/OTel`、`Observability/可观测性`、分布式追踪、SLO、SLA。
- 数据：`ClickHouse`、`Redis`、`Kafka`、`RabbitMQ`、`Data warehouse/数仓/数据仓库`、CDC、OLAP、ETL。

仅声明表中的别名相等，不推断其他产品、概念或英文翻译相等。缩写可能在不同团队有不同含义；可关闭默认表，维护自己的表。

## 业务词与术语别名

`Bm25Word` 决定中文/混合词的切分；`Bm25Term` 决定哪些完整表达可用同一个标准术语检索。带空格的英文专业短语使用 `Bm25Term`。

```csharp
using Maomi.LLM.Runtime.BM25;

var tokenizer = new Bm25MultilingualTokenizer(
    userWords: new[] { new Bm25Word("猫咪推理平台") },
    terms: new[]
    {
        new Bm25Term("maomi inference", "猫咪推理引擎", "MaomiInference"),
        new Bm25Term("data lineage", "数据血缘", "lineage"),
        new Bm25Term("change request", "变更申请", "CR")
    },
    stopWords: new[] { "the", "的" });

var index = new Bm25Index(tokenizer: tokenizer);
index.AddText("deploy", "MaomiInference 支持 Kubernetes部署与 OAuth2认证。", "部署手册.md");
index.AddText("lineage", "Data lineage tracks data transformations.", "数据手册.md");

var deployments = index.Search("猫咪推理引擎 K8s");
var lineage = index.Search("数据血缘");
var tokens = tokenizer.Tokenize("GetHTTPResponse、Redis 与 LLM推理");
```

术语定义和公开别名列表均不可变。构造时统一 NFKC、大小写、连续空白、常用弯引号和不换行连字符；输入与查询使用同一套处理。

匹配采用最长、不重叠的完整表达。英文别名要求词界，不会因为 `mail` 含 `ai` 就认为它是 AI；中英文相接可成为词界，例如 `K8s部署`。句末标点和英文所有格可作为短语边界。驼峰与分隔符拆分后的标识符组成部分也可命中术语，关闭 `SplitIdentifiers` 可禁止这类补充匹配。

别名命中生成 `@term:<标准名>`，不用把所有别名再扩展一遍。同一标准术语在一次分析（一个源块或一次查询）中只生成一个标签，避免完整表达、缩写和组成部分重复抬高词频。原词与普通词干的实际出现次数仍正常计数。`@stem:` 和 `@term:` 是内部检索词项，`Search` 返回的 `Text/Start/Length` 始终对应原始资料。

这不是严格的短语搜索接口：检索仍按全部词项 OR 召回，普通词项也可能带来部分匹配。相同缩写映射到两个不同标准名会被拒绝；相同标准名的自定义定义可给内置定义补充别名。若需要改变内置缩写的含义，应设置 `UseBuiltInTechnicalTerms=false`。

## 从文件导入术语表

TSV 格式为 `标准名<TAB>别名<TAB>别名`，英文短语中的空格可以直接保留：

```text
maomi inference	猫咪推理引擎	MaomiInference
data lineage	数据血缘	lineage
change request	变更申请	CR
```

```csharp
using var reader = File.OpenText("business-terms.tsv");
var tokenizer = Bm25MultilingualTokenizer.FromTermDictionary(reader);
var index = new Bm25Index(tokenizer: tokenizer);
```

保留 reader 生命周期，支持 BOM、空行、行首 `#` 注释；接受取消。最多 10,000 个标准术语，每项最多 32 个别名；所有别名（含标准名）合计最多 20,000 项、规范化后最多 1,000,000 个 UTF-16 单元。标准名最多 64、单个别名最多 128 个 UTF-16 单元；文件最多 2,000,000 个字符，每行最多 8192 个字符。合并内置表后也执行总量限制。

## 可选行为

```csharp
var tokenizer = new Bm25MultilingualTokenizer(options: new()
{
    StemEnglish = true,
    SplitIdentifiers = true,
    UseBuiltInTechnicalTerms = true,
    Chinese = new()
    {
        UseBuiltInDictionary = true,
        IncludeSubwords = true,
        IncludeUnknownBigrams = true
    }
});
```

默认不自动删除英文或中文停用词。显式停用词作用于规范化的原词；配置为标准名时也阻止该术语标签。术语标签是单独的检索信息，停用某个别名不代表排除整个主题。英文词干、别名和标识符补充项会增加索引词项与内存开销；实际容量和相关性需在业务语料上评测。

旧的 `Bm25ChineseTokenizer` 和 `Bm25RuleTokenizer` 仍可显式使用。新建默认索引保存为 v3，包含全部选项、用户词、术语别名、停用词、词典/术语表指纹。v1/v2 快照继续恢复原分词器与原分数，不会自动升级到新规则；升级需要重新导入资料。原始文档快照本身仍在加载时重建倒排表。

## 验证依据与边界

测试包括英文词形、独立 Porter 样本、C++/C# 区分、带符号词项、驼峰标识符、跨脚本词界、显式中文/英文别名、空格短语、标点与所有格、词典导入、资源/取消、配置恢复和 v1/v2 兼容。

另使用独立的 [Snowball Porter 测试数据](https://github.com/snowballstem/snowball-data/tree/019921c3a41c2b70063ee3feb215a00c8e594597/porter)核对纯后缀算法：42,603 条记录中筛选 42,589 个长度不超过 64、仅含小写 ASCII 字母的词，结果全部匹配。此检查针对 `Bm25EnglishStemmer`，不等同于完整分析器的输出，因为完整分析器保留原词、保护术语并补充不规则变化。

术语表由项目维护，不是训练模型；没有自动识别任意专业名词、学习企业缩写、自动翻译或跨语言语义推理。新的内部产品名、业务缩写及行业等价表达需要显式配置。固定字符分块也可能截断英文词或专业短语，长术语需要合适的块长和重叠。

2026-12-08 本机验证：BM25 **44/44**，当前全量 Runtime Release JIT／Windows x64 本地 AOT **222/222**，现有 CLI **54/54**；解决方案构建零警告、零错误。详细命令、数据版本及日志位置见实施与验证记录（本地资料）。


模块迁移后，调用方需引用 `Maomi.LLM.Runtime.BM25`（仅依赖Core）；公开namespace和检索/持久化API保持。CLI无BM25命令，不引用此包。[模块契约](../runtime-modules.md)。
