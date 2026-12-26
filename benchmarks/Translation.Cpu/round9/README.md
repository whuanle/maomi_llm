# IndexTranslate BF16 连续补位公开接口回归

[完整回放记录](continuous.json)中 40 句英文到中文的译文、提示词元和生成词元全部与[第六轮 FIFO 参考](../round6/results/index.8.fifo.json)一致。使用正式运行库，八个客户端、一个会话、最多三行同时解码。单轮总耗时 139.732 秒，其中 38 句参与过三行同步解码，1 句最高两行，1 句全程单行。会话修订号增加 4，对应两次重置和两次提交。旧单句接口和整批提交接口均未改动。

| 句/秒 | 整句 P50 秒 | 整句 P95 秒 | CPU ms/句 | 平均占核 | 托管分配 MiB/句 | 进程峰值工作集 MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 0.2863 | 25.14 | 38.13 | 9246.9 | 2.65 | 2.05 | 3865.2 |

本轮用于验证公开 API 的输出和资源释放。调度由真实的客户端回复驱动，计时含排队、分词、预填充、解码及整句送达。不同轮次的机器负载和 CPU 占用有变化，未做同批交替基线测试，不能从历史数字推断稳定加速比、尾延迟改善或长期吞吐。这里没有计入 HTTP 开销。

## 接入

```csharp
await using var runtime = model.CreateInferenceRuntime(new()
{
    MaxOperationStateBytes = 105L << 20,
    MaxRetainedInputBytes = 512 << 10
});
await using var session = runtime.CreateIndexTranslateContinuousSession(model, maxBatchSize: 3);
var queue = System.Threading.Channels.Channel.CreateBounded<IndexTranslateTranslationItem>(8);
var first = new IndexTranslateTranslationItem(new("Good morning!"));
var second = new IndexTranslateTranslationItem(new("The train arrives at noon."));
await queue.Writer.WriteAsync(first);
await queue.Writer.WriteAsync(second);
queue.Writer.Complete();
while (await queue.Reader.WaitToReadAsync())
    await session.DrainAsync(() => queue.Reader.TryRead(out var item) ? item : null);
Console.WriteLine((await first.Completion).Text);
Console.WriteLine((await second.Completion).Text);
```

示例先写入两个请求再启动消费。实际服务可按[回放程序](Program.cs)把生产和消费分开运行，生产者入队成功后直接等待该项的 `Completion`，不必等整个 `DrainAsync`。调用方负责队列容量、排队取消、关停及未交付项的清理。回调由运行库的计算线程同步调用，不可等待或阻塞。尚有活跃行时，返回 null 只跳过本次补位；没有活跃行且回调返回 null 才结束。每个请求对象只能交一次。返回的计数包括已接手的无效请求和取消请求。需要整批原子回滚或词元流时继续使用 `CreateIndexTranslateTranslationBatchSession`。

- 仅显式创建连续会话启用，模型须为 BF16。槽位数 1、2、3 对应操作状态上限 65、85、105 MiB，每个活跃任务另保留 512 KiB 输入额度，工作区和 KV 单独核算。每条原文先限制 65536 个 UTF-16 码元，源语和目标语各 32 个码元，再执行分词器的 65536 字节及完整提示 512 词元限制。
- 缺省启用模型现有线性状态池，按槽位数限制归还的空闲数组对，归还前清零。传入完整 options 时采用其属性值，若需复用请显式指定 `ReuseLinearState` 和 `MaxRetainedLinearStates`。
- KV 为追加写入，物理容量等于槽位数乘以 `512 + MaxNewTokens - 1`。每行只预留实际提示和所有可能回写的解码输入。当前窗口装不下的队首占一个空位，其他行提前结束释放预留后可再次判断，必要时排空重置。跨窗保留原请求，新窗重新分词。
- 单项取消在计算片段边界生效。遇到无效输入仍允许已有行解码，还限制连续预填充次数，防止反复取消拖住活跃行。单项错误只影响该项。若整个任务取消、运行库出错或取队首回调抛异常，已交付结果保留，已接手但未交付的项全部终结。普通提交使用非流式 Core 任务，默认无超时，长时间运行的服务应提供关停令牌。
- `PeakBatchSize` 在完成后读取，表示该项参与过的最大同步解码宽度，仅预填充则为 1。结果中的缓存长度对应本行，可直接与独立单句比较。

## 复现

运行库代码 `098f785`，Windows x64、i5-13600KF、.NET SDK 11.0.100，Release JIT。工作线程和子进程固定逻辑 CPU 16–19，最多四个计算许可。原始模型 `model.safetensors` 的 SHA-256 为 `2f499211fe352913464be69365e2e5724f913051efb3ae2b6fd0fa617a4c0b60`，需要相邻的配套文件。

采用[第八轮 compact 回放](../round8/results/20261227.compact.json)中 20261227 的 FLORES dev 五组各八句及顺序，从 warmup 取三句短句预热。预热和加载不计入整轮计时，峰值工作集含预热和加载。每个客户端收到整句后才投递下一句。分位数用最近秩，CPU 和托管分配按总量除以 40，平均占核为进程 CPU 时间除以墙钟时间。驱动核对第八轮输出，独立复核脚本对照第六轮参考、重建输入顺序并检查客户端时间线。

在仓库根目录执行，已有原始记录只需第一条 Python 验证命令。

```powershell
$r = "benchmarks/Translation.Cpu/round9"
python -B "$r/verify.py"

(Get-Process -Id $PID).ProcessorAffinity = 983040
$env:DOTNET_PROCESSOR_COUNT = "4"
$env:DOTNET_TieredCompilation = "0"
$weights = "G:/models/maomi-bench/index-translate-2b/model.safetensors"
$out = "artifacts/mt9"
dotnet build "$r/Round9.csproj" -c Release -p:NuGetAudit=false -p:UseSharedCompilation=false -m:3 --artifacts-path "$out/build" -o "$out/driver"
if ($LASTEXITCODE) { throw "driver build" }
dotnet "$out/driver/Round9.dll" $weights "$out/continuous.json"
if ($LASTEXITCODE) { throw "replay" }
python -B "$r/verify.py" "$out/continuous.json"

dotnet build tests/Maomi.LLM.IndexTranslate.Tests -c Release -p:NuGetAudit=false -p:UseSharedCompilation=false -m:3 --artifacts-path "$out/build" -o "$out/tests"
if ($LASTEXITCODE) { throw "tests build" }
$test = "$out/tests/Maomi.LLM.IndexTranslate.Tests.dll"
dotnet $test --continuous $weights
if ($LASTEXITCODE) { throw "continuous" }
dotnet $test --batch $weights
if ($LASTEXITCODE) { throw "atomic batch" }
dotnet $test --state
if ($LASTEXITCODE) { throw "linear state" }
dotnet $test --workspace
if ($LASTEXITCODE) { throw "workspace" }
```

[公开接口测试](../../../tests/Maomi.LLM.IndexTranslate.Tests/ContinuousTests.cs)用短句和长句分别核对单句参考，覆盖空队列后补位、短句提前交付、重复提交、非法输入、连续拒绝、在途取消、回调异常、恢复、预算拒绝、并发保护和关闭。单槽测试令所有请求仅生成一个 EOS，连续提交到必须跨窗，检查队首无丢失。原有 `--batch` 检查两行和三行整批输出、流式顺序、失败与取消回滚。旧的第七、八轮仍按[原说明](../round8/README.md)使用独立输出目录注入原型，不向正式库注入任何原型或测试钩子。
