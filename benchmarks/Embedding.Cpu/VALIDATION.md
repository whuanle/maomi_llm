# 集成回归清单

Windows x64，2026-12-26。所有构建和消费均为本地开发用途。压测数据在 [results](results/summary.csv)，独立实验的环境限制见各自说明。

| 范围 | 已执行的检查 |
|---|---|
| 整体 | Maomi.LLM.slnx Release，0 警告，0 错误。首次因未发布依赖和全局缓存中的旧 Video 包失败，替换两个视频消费测试的隔离包源后通过 |
| 通用契约 | Runtime.Embedding 8/8、Runtime.CoreOnly 205/205、Runtime 328/328 |
| 共享数学 | 6 组 MiniLM Q8、36 组 FFN、165 组投影与 65,536 种半精度编码，见 [日志](results/cpu-checks.txt)。修正测试项目缺少 BertFloatMath 源链接 |
| BERT | 四个模型各 29 条独立参考，词元、分量、隐藏层、8×8 检索、生命周期、混合家族与损坏资源，见 [日志](results/families.txt) |
| BERT 与 MiniLM | [专用测试](bert.md) 8 种权重配置，16 个首用取消与重试情形。win-x64 Native AOT 的默认指令集和 AVX2 分别测试 16 个组合。MiniLmConsumer 用三种 GGUF 验证双会话、忙、取消、错误与重试 |
| Encoders 与 JevEmbed | [JIT、AOT、分词边界、长文本、资源释放及独立包消费](encoders.md)。Jev AOT 是 25 项冒烟检查，1,024 长度对照在 JIT 中完成 |
| Web | [调度单测与 Kestrel](web.md) 及独立发布目录的 Maomi.LLM.Web.Tests.ps1，带 BGE 真实权重，未提供可选 Indra 权重。旧 YOLO 检查只发送五条，现有图像队列能等待 32 条，因而无法观测共享拒绝。改成五个 ID 各 20 条交错突发，每个 ID 仍低于队列容量，保留同时观测成功与 429 的断言。未改视频与图像生产路径 |
| NuGet | [本地消费脚本](packages.ps1) 单独打包 Runtime、Embedding、四实现包、Models 与 BM25。使用独立还原目录。net8.0、9.0、10.0、11.0 均执行 similarity、search、batch、cross、HybridSearch --eval。完整 EmbeddingDemo eval 在 net11.0 复跑，见 [历史分数](examples-check/README.md) |
| 文档 | 独立站点 tests 下 37/37 项通过。Playwright Chromium 查看两种语言的嵌入页及图表。[路由检查](verify_site.py) 验证十个页面单一主标题、14 张 SVG 的 XML 和内容、12 个 CSV 与基准文件的字节一致性。开发浏览器中外部统计请求受 DNS 或 CSP 限制，本地文档渲染与下载通过 |

## 包源与构建

当前机器有其他任务使用的同名 0.1.5 缓存，不能覆盖全局 NuGet 包。完整构建在代码仓库根目录执行。使用合并基线已有的本地包作为内部源，SDK 与第三方依赖来自已有缓存。两个视频消费测试使用 [固定源映射](isolated.config) 排除旧缓存。

```powershell
$lab = 'G:/embed-lab'
$feed = 'G:/maomi-ocr-main/artifacts/merge-1223-pack'
dotnet restore Maomi.LLM.slnx -p:NuGetAudit=false "-p:RestoreAdditionalProjectSources=$feed" "-p:RestorePackagesPath=$lab/solution-pkgs" -p:RestoreFallbackFolders=G:/.nuget/packages --artifacts-path "$lab/solution"
foreach ($name in 'AotConsumer','PackageConsumer') {
    dotnet restore "tests/Maomi.LLM.Yolo.Video.$name" --force --configfile benchmarks/Embedding.Cpu/isolated.config --packages "$lab/video-clean" --artifacts-path "$lab/solution" -p:NuGetAudit=false
}
dotnet build Maomi.LLM.slnx --no-restore -c Release -p:UseSharedCompilation=false -m:2 -p:NuGetAudit=false --artifacts-path "$lab/solution"
$p='Maomi.LLM.Embedding.Families.Tests'
dotnet "$lab/solution/bin/$p/release/$p.dll" --root "$lab/models" --reference F:/workspace/maomi_llm/artifacts/embedding-small-models-20261209/reference --mode auto --fma auto --suite all --json "$lab/families.json"
dotnet publish src/Maomi.LLM.Web -c Release -o "$lab/web"
./tests/Maomi.LLM.Web.Tests.ps1 -Executable "$lab/web/Maomi.LLM.Web.exe" -ModelRoot "$lab/models"
```

站点在 maomi-docs 外层目录运行 `npx tsx --test --test-concurrency=1 tests/*.test.ts`，本地开发服务器绑定 127.0.0.1:18594，统计目录指向实验目录。回到基准目录执行 `python verify_site.py`，需 beautifulsoup4。没有部署、推送或发布包。

## 归档复算

在独立空目录仅放入 Python 脚本、requests.zip、requests.sha256、numeric.csv 和 retrieval.csv。执行解包、汇总、生成主报告，1,902 个原始文件通过压缩包校验。rounds.csv、summary.csv、lengths.csv、RESULTS.md 四份输出与原文件逐字节相同。另用本地 .bin 文件逐项复核旧向量摘要与输入清单。三个主档轮次的 API 键、有效长度、截断和 3,600 条成功 HTTP 结果逐一匹配。components.zip 包含 74,814 条逐向量误差记录。分钟级测试的 54,000 条重复回放单独统计。
