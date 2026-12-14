# Runtime 会话、任务与 KV cache

本页描述 `Maomi.LLM.Runtime.Inference` 与 `Maomi.LLM.Runtime.State` 的首版公共契约。它们提供会话/任务调度和独立缓存状态；通用计算图执行器及原系列的图迁移仍是另一项工作。

## 所有权与身份

| 对象 | 公共身份 | 所有者与边界 |
|---|---|---|
| 已加载模型 | `LoadedModel.InstanceId` / `ModelInstanceId` | Core 持有只读权重与常量，多会话共享；重新加载产生新身份 |
| 业务对话 | 可选 `ConversationId` | 宿主的关联信息，不是授权凭证或缓存兼容证明 |
| 执行会话 | `InferenceSessionId` | Core 保留模型 lease、会话版本与可选 KV；空闲不申请完整的旧 profile 工作区 |
| 独立序列 | `InferenceSequenceId` | 首版每会话一条；显式 Reset 产生新序列身份 |
| 一次任务 | `InferenceTaskId` | 每次成功提交产生独立 ID；不使用线程 ID 或 `.NET Task.Id` |
| 外部请求 | 可选 `RequestId` | 只用于关联，不提供自动去重、重试或分布式 exactly-once |

Core 记录都是进程内、有界的。重启恢复、用户权限与聊天历史持久化由宿主管理。查询不到过期 ID 表示 not found，不能当作任务成功。完成结果与消费端保留的事件归调用方所有。

## 创建与调用

`InferenceRuntime` 与 `ModelLoader` 必须使用同一个 `MemoryBudget`；创建会话时核对精确的 Adapter 对象。现有同步 `Create…Session` / `Run` 入口继续保留。

```csharp
// adapter 与 program 由系列实现提供；program 是 InferenceProgram<TInput,TOutput>。
await using var runtime = new InferenceRuntime(loader.Budget, new InferenceRuntimeOptions
{
    WorkerCount = 2,
    MaxQueuedTasks = 16,
    MaxSessions = 32,
    MaxRetainedInputBytes = 4 * 1024 * 1024,
    MaxTerminalRecords = 128
});
await using var session = runtime.CreateSession(model, adapter, program,
    new InferenceSessionOptions { ConversationId = "conversation-1" });
var task = session.Submit(input, new InferenceSubmissionOptions
{
    ExpectedRevision = session.Snapshot.Revision,
    RequestId = "request-1",
    Timeout = TimeSpan.FromSeconds(30)
});
var result = await task.Completion;
```

完整、可编译的外部模块见 [Core-only 公开消费者](../tests/Maomi.LLM.Inference.PublicConsumer/Program.cs)、[ProbeProgram](../tests/Maomi.LLM.Inference.PublicConsumer/ProbeProgram.cs) 和 [公开 Adapter](../tests/Maomi.LLM.Inference.PublicConsumer/ProbeModel.cs)。这些程序集没有 Core 友元权限。

同一会话从任务准入开始就持有单写入权，包括排队时；第二次提交返回 `SessionBusy`。不同会话可以并行。`ExpectedRevision` 用于拒绝过时提交，不能把并发消息或重试默认为下一轮输入。

## 程序与计算片段

系列或桥接模块实现 `InferenceProgram<TInput,TOutput>`：

- `WorkspaceBytes`：同步片段所需的最大临时 scratch。
- `OperationStateBytes`：任务跨片段持有的托管状态额度。
- `GetInputBytes`：本次输入保留额度。输入必须不可变，或在完成前将其所有权交给任务。
- `CreateOperation`：创建实现 `ExecuteStep(InferenceContext, CancellationToken)` 的操作。

每个片段返回 `InferenceStep<TOutput>.Yield(delta)` 或 `Complete(output, delta)`。Core 使用固定 worker 执行同步片段，在已有共享 `CpuScheduler` 下取得 CPU 准入。Yield 回到 FIFO 就绪队列尾部；它允许其他任务获得运行机会，但不代表自动 batching 或抢占正在执行的算子。

`InferenceContext` 是当前线程、当前片段内有效的 ref struct，通过回调提供已校验 tensor、typed constants 和工作区借用。`context.Cache` 只能读写/推进事务，没有 Commit/Dispose 权力。不得把 Span 跨 await 保存；跨片段状态放在声明过的 operation 状态或会话缓存中，scratch 内容不是持久状态。

程序属于受信任的进程内 C#。它必须合作检查取消，内部并行任务必须在片段返回前全部 join。额度声明不构成任意插件代码的进程内存沙箱；Core 不提供强制中止托管线程的能力。

## 任务状态与事件

任务状态为 `Queued`、`Running`，最终进入 `Completed`、`Failed`、`Cancelled` 或 `TimedOut`。`CancellationRequested` 与最终状态分开：`Cancel()` 或 `runtime.Cancel(id)` 请求停止，`Completion` 才表示同步片段及内部资源清理已经结束。

`Completion` 返回 `InferenceResult<TOutput>`；检查 `Status`、`Output` 和有界 `Error`。程序错误、资源限制、超时、慢消费者等以明确原因报告，不依赖异常文本推断。任务结果不会因为随后取消而从成功改为失败。

在调用 operation 的 Dispose 前，Core 会等待已经开始的 token 取消回调并封闭后续 token 通知，防止回调访问正在释放的 operation 状态。Dispose 期间到达的取消仍可在提交决定前改变任务结果，但不会再启动该 token 的回调。回调必须及时返回，不能同步等待自身任务完成。

默认 `Streaming=false`，只等待 Completion 不需要消费事件。启用时应同时消费 `task.Events`：

```csharp
var task = session.Submit(input, new InferenceSubmissionOptions { Streaming = true });
await foreach (var item in task.Events)
{
    // 每条事件有 TaskId、SessionId、SequenceId、EventIndex、Revision 和终止标志。
    // 宿主据此忽略旧任务事件。
}
var result = await task.Completion;
```

事件是有界的消费流，不是持久化广播日志。数据缓冲满时首版明确终止任务并回滚，报告 SlowConsumer；不让 CPU worker 等网络，也不默默漏掉中间 token 后继续报告成功。单条 delta 有字符上限，终止事件有独立预留容量。

`runtime.TryGetTask(id, out snapshot)` 查询活动/保留的终态快照。终态记录按数量和 TTL 回收，不保留无限任务结果、输入或完整异常对象。任务句柄自身仍可提供调用方持有的完成结果。

## KV 布局与事务

`KvCacheLayout(layers, kvHeads, headDimension, maxTokens, elementType, blockTokens)` 支持 F32/F16/BF16 KV，与模型权重编码独立。数据采用每层 K/V 的 token-major 分块存储，按需分配，并在数组分配前预留 payload、token ID 及保守的管理额度。

此布局面向普通 attention/GQA，不能直接解释所有架构的压缩状态或任意 KV 排列。系列必须明确转换或使用相容的执行实现；Core 不会从 Q4 权重推断 KV 也是 Q4。

每个任务在当前序列上开启事务：

1. 写入只允许追加或重写任务自己的未提交尾部，禁止覆盖已提交前缀。
2. 各层 K、V 以及 token ID 分别记录连续写入范围。
3. 只有全部覆盖目标范围，`AdvanceTo` 才推进有效 token 数。
4. 成功由 Core Commit，一次性推进会话版本；取消或失败回滚到任务开始的前缀。
5. 回滚归还新增块，并清除已有最后块中的无效尾部，后续任务不能读到残留内容。

有效长度只代表已计算的 KV。最后采样或发送的 token 可能尚未执行 Forward，不能自动计入有效长度。模型输出如何处理 EOS、采样、用户中断显示和聊天模板，仍由任务/系列的输入输出语义定义。

任务结束后 KV 可以保留；CPU permit 和任务临时状态被释放。关闭会话后才能归还其 KV 与模型 lease。首次版本没有跨会话 prefix sharing、fork、写时复制或磁盘缓存。

## 回收、关闭与限制

- 缓存和会话 TTL 默认关闭；配置 TTL 后，可通过 `TrimIdleResources()` 以及准入时维护执行回收。没有承诺一个后台定时器在无任何调用时自动运行，宿主可定期调用维护入口。
- 只回收空闲缓存，不回收正在使用的任务状态。缓存被回收后保留会话版本，标记 `NeedsContext`；必须显式提交 `RebuildCache=true` 并提供完整上下文，或调用空闲会话的 `ResetSession()`。失败/取消的重建不能把空缓存标为可正常续写。
- Reset 清除缓存、增加会话版本并改变 sequence ID；不会自动删除宿主保存的聊天记录。
- `ResetSession()` 释放全部 KV 块。`ResetSession(retainedKvBlocks)` 允许同一空闲会话保留指定数量以内的已有块，并清零 K、V 和 token ID。逻辑长度仍归零，超出上限的块立即释放。保留容量继续占用预算，即使下一次提交未能入队。空闲缓存过期和会话关闭仍释放全部块。清零在重置的临界区内执行，建议按常用输入长度设置小上限。参见混元实测（本地资料）。
- `DisposeAsync` 关闭准入、请求停止、等待片段退出后释放；Runtime 关闭会 join 自己的固定 worker。共享 `CpuScheduler` 仍归调用方所有，Runtime 不将其一并关闭。
- 正在释放的会话会持续计入 Runtime 跟踪，直到物理清理结束并发布 Closed。operation 或常量释放回调中同步关闭自身/祖先的会话或 Runtime 会明确拒绝，避免等待自身；回调退出后继承上下文的异步工作可以正常关闭。
- 模型 `Dispose()` 的原有语义保留：拒绝取得新 lease，已有 lease 延后权重释放。若宿主要停止某组现有会话，应关闭这些会话或 Runtime。

主要限制分别为 worker 数、worker+等待任务总数、会话数、全部任务保留的输入字节、operation 状态和 scratch 上限、事件数量/字符数、终态记录数量/TTL，以及共享 MemoryBudget 的总字节/会话/CPU 额度。总受控账本不是 OS RSS 上限。

## 兼容与验证范围

[MiniLM 公开消费者](../tests/Maomi.LLM.Inference.MiniLmConsumer/Program.cs) 现已直接使用系列生产 `MiniLmEmbeddingProgram` 和 Runtime 扩展入口；旧同步入口也转发到同一程序，执行期间不创建旧 Session。它使用 Core 的单步任务/工作区机制，不宣称已经迁移成通用计算图，也不引入 MiniLM KV。具体变更、兼容性与本轮验证见 MiniLM 生产迁移（本地资料）。历史 REPORT 中的桥接测试记录保持其原有范围，不能代替本轮验收。

`LoadedModel.CreateInferenceRuntime(options)` 可使用模型原预算创建调用方拥有的 Runtime；共享宿主仍可直接使用 `new InferenceRuntime(loader.Budget, options)`。准入时维护继续回收过期会话/缓存/终态记录，保留空闲 worker scratch 以供后续任务复用；显式 `TrimIdleResources()` 和 Runtime 关闭会回收空闲 scratch。阻塞兼容入口可用 `CpuScheduler.IsExecutingOnCurrentThread` 检查当前线程是否已持有 CPU permit，避免持有 permit 等待另一 worker 的死锁。

Core 的模块化图执行、特殊布局扩展、真实生成系列迁移与质量验证见 泛化架构设计（本地资料）。本次任务层的实际命令与日志保存在 `artifacts/runtime-sessions-tasks-kv/`；发布/平台资格需以对应产物的独立记录为准。

本轮结果见验收记录（本地资料）：Core Release JIT/AOT 各185/185，原 Runtime241/241，外部公开消费者 JIT/AOT 各4,003任务；另有全新缓存的本地包消费者和三种 MiniLM 精度的兼容桥验证。

## 按输入资源声明与错误兼容更新

`GetWorkspaceBytes(input)` / `GetOperationStateBytes(input)` 是新增 virtual 方法，默认返回旧 program 最大声明。Core 先校验负数、program 最大值、runtime 实际限额与总预算，再取得任务/writer；declaration getter 的异常不取得资源。Submit 先识别可复用的已计费 Core arena，仅为新增 scratch 容量预留预算，不重复计费；首次计算在创建 operation 前将新增容量的预算凭证转给 arena。arena 在任务跨 yield 期间保持归属，完成后可复用，由显式 Trim 或 runtime drain 释放。arena descriptor/pool 最多 WorkerCount+MaxQueuedTasks 个，系列不取得 owner。无 scratch 的轻任务可用 0 workspace，且不会被 program 的最大 forward workspace 阻挡。

预算不足可比首版更早在 Submit 同步拒绝。InferenceFailure 的 Message<=512、ObjectName/ParameterName 各<=128，Kind 是稳定参数/Disposed 分类；不保留原异常/stack。同步兼容入口通过 InferenceCompatibility 重建相应异常。公共 record/包需匹配 0.2 发布列车并重编译旧消费者。本轮实现与验证（本地资料）。这没有改变 State KV 的原有事务协议，也不是通用计算图迁移。
