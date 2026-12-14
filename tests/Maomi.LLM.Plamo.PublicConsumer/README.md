# PLaMo 公共消费者

独立公共接口消费者，仅引用家族公共项目（Core为传递引用），无reflection、InternalsVisibleTo或测试runtime hook。参数恰好三个：`model.safetensors`、资格化PLaMo reference root、全新输出目录。reference root是包含`reference-v1/index.json`的`community-native/plamo`，不是模型目录。

仓库根目录的重放命令（`replay-01`必须是新输出名）：

```powershell
dotnet build tests/Maomi.LLM.Plamo.PublicConsumer/Maomi.LLM.Plamo.PublicConsumer.csproj -c Release --artifacts-path artifacts/marian-inference-migration/20261209-01a25999/community-native/plamo/delivery/replay-public-jit-01
dotnet artifacts/marian-inference-migration/20261209-01a25999/community-native/plamo/delivery/replay-public-jit-01/bin/Maomi.LLM.Plamo.PublicConsumer/release/Maomi.LLM.Plamo.PublicConsumer.dll G:/models/maomi-bench/plamo-3-translate-0.8b/maomi-plamo-bf16/reference-v2-contextual-decoder/model.safetensors artifacts/marian-inference-migration/20261209-01a25999/community-native/plamo artifacts/marian-inference-migration/20261209-01a25999/community-native/plamo/delivery/replay-public-jit-output-01
dotnet publish tests/Maomi.LLM.Plamo.PublicConsumer/Maomi.LLM.Plamo.PublicConsumer.csproj -c Release -r win-x64 -p:PublishAot=true -p:OS=Windows_NT --artifacts-path artifacts/marian-inference-migration/20261209-01a25999/community-native/plamo/delivery/replay-public-aot-01 -o artifacts/marian-inference-migration/20261209-01a25999/community-native/plamo/delivery/replay-public-aot-out-01
artifacts/marian-inference-migration/20261209-01a25999/community-native/plamo/delivery/replay-public-aot-out-01/Maomi.LLM.Plamo.PublicConsumer.exe G:/models/maomi-bench/plamo-3-translate-0.8b/maomi-plamo-bf16/reference-v2-contextual-decoder/model.safetensors artifacts/marian-inference-migration/20261209-01a25999/community-native/plamo artifacts/marian-inference-migration/20261209-01a25999/community-native/plamo/delivery/replay-public-aot-output-01
```

这些是按实际CLI参数和已成功构建参数整理的重放命令；Task5没有重新执行这组完整JIT/AOT消费者。Task4实际命令、退出码、日志在 acceptance/commands.json（本地资料），实际结果为`public-jit-run-v2/result.json`与`public-aot-run-v2/result.json`。Task5新增且实际执行的async/sync/manual公共示例见 迁移文档（本地资料）。

两种已验收执行均覆盖完整33-token FLORES0001、max1、invalid-language rollback、owner close后既有lease重试、结果跨重跑和全部teardown、完整十进制sampled IDs含EOS、terminal iff last/null、status/index/revision/IDs及每次104个missing/extra/type/identity/content mutation拒绝，最终受控资源归零。

JIT实测FDD.NET10.0.11、DynamicCode/AVX2/FMA true；Windows x64 portable AOT实测compiler/runtime10.0.15、DynamicCode/AVX2/FMA false、scalar。未声称全部60条AOT/scalar。报告使用已知产物路径；AOT managed assembly条目可能null，PE/PDB/ILC和全部references由外层phase provenance绑定。保留初版Assembly.Location IL3000失败历史。Task5修改前README保存为delivery/preimages内原字节，历史索引通过显式映射验证。
