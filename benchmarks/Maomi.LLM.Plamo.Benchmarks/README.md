# PLaMo 独立 benchmark

公共API Release benchmark。参数为完整`model.safetensors`路径、全新输出目录、可选warm iterations（至少3，默认3）。`--artifacts-path`是build参数，不传给已编译程序。仓库根目录重放（两个replay目录均须全新）：

```powershell
dotnet build benchmarks/Maomi.LLM.Plamo.Benchmarks/Maomi.LLM.Plamo.Benchmarks.csproj -c Release --artifacts-path artifacts/marian-inference-migration/20261209-01a25999/community-native/plamo/delivery/replay-benchmark-build-01
dotnet artifacts/marian-inference-migration/20261209-01a25999/community-native/plamo/delivery/replay-benchmark-build-01/bin/Maomi.LLM.Plamo.Benchmarks/release/Maomi.LLM.Plamo.Benchmarks.dll G:/models/maomi-bench/plamo-3-translate-0.8b/maomi-plamo-bf16/reference-v2-contextual-decoder/model.safetensors artifacts/marian-inference-migration/20261209-01a25999/community-native/plamo/delivery/replay-benchmark-output-01 3
```

Task4实际成功命令在 commands.json（本地资料），实际数据在 benchmark-run-v1/result.json（本地资料）。Task5未重跑benchmark，上面为与实际CLI一致的新目录重放命令。README旧字节已存delivery/preimages。

保存load（含全文件SHA）、runtime/session创建、first、至少3次独立warm、完整输出/IDs、processwide allocated bytes、controlled-memory/RSS/heap checkpoints/highwater及finalzero。Hello实际source/input/generated/cache为4/25/6/30，真实mapped BF16 neural forward。

既有结果：load1.1962102s/session.0063155s/first5.6432262s，warm[5.2082043,5.2055317,5.1785677]s；generated tokens/s含EOS end-to-end约[1.152,1.153,1.159]。load/session/first allocated bytes为84686952/38184/52088496，warm为[597888,597864,596848]；controlled highwater2142543675bytes、final bytes/sessions均0。throughput包含Submit/reset、prefill、sampling、Publish、commit和stream消费；observed inter-sample window排除prefill/Publish但包含scheduling，不是kernel-only decode。

i5-13600KF共享主机与本方full60/capacity/AOT及其他chats并行，完整SHA预热文件缓存。仅Hello小范围；没有隔离capacity、稳定speedup或旧native baseline比较。完整真实512/160资格化是执行包络证据，不是空载吞吐。详见 迁移文档（本地资料）。
