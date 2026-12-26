# IndexTranslate native CPU translation

Use `IndexTranslateRuntime.Load("models/index-translate-2b/model.safetensors")` with the original `config.json`, `tokenizer.json` and `tokenizer_config.json`. The adapter verifies the entire pinned file and binds the 320 language tensors out of 632. Text translation uses the 33 added tokens in the tokenizer configuration. Vision and MTP inference are outside this profile.

## Standalone GGUF

Convert the pinned BF16 directory with the [exporter](../../tools/model-export/export_hunyuan_gguf.py).

```powershell
python tools/model-export/export_hunyuan_gguf.py $bf16Directory $outputDirectory --formats Q8_0 Q4_K Q4_K_M
```

Pass the generated file directly to `ModelLoader.Load` with the existing
adapter and session factories. The `maomiindextranslate` profile requires
the exact file length and SHA-256 for each format, including during inspection.
The file embeds the configuration, source manifest and all 12 auxiliaries.
The 187 matrices remain mapped. Q4_K_M uses Q6_K for the tied vocabulary,
V, fused linear-attention QKV and FFN down projections. Other matrices use Q4_K.
GGUF projections use continuous F32 accumulation. Convolution taps and
normalization weights use F32, and position IDs retain their little-endian
bytes. See the quality and file digests（本地资料）
and Q4_K measurements（本地资料）.
The Q8_0 and Q6_K results（本地资料）
include a separate six-thread recheck. The follow-up measurements（本地资料）
cover longer prompts and parallel GGUF gate/up projections.

## Batched decoding

Submit two or three inputs that are ready together. Set the runtime operation
state limit to at least 85 MiB for two inputs or 105 MiB for three. The default
64 MiB limit is sufficient for the original single-request path. The batch
shares projection weights and workspace. Each row has independent convolution
and recurrent state, positions, KV history and termination. Input, workspace
and KV charges are separate. The CPU budget still belongs to the loader.

```csharp
await using var runtime = model.CreateInferenceRuntime(new() { MaxOperationStateBytes = 105L << 20 });
await using var batch = runtime.CreateIndexTranslateTranslationBatchSession(model);
var task = batch.Submit([new("The train arrives at noon."), new("Hello, world!")]);
var result = await task.Completion;
if (result.Output is null) throw new InvalidOperationException(result.Error?.Message);
foreach (var translation in result.Output) Console.WriteLine(translation.Text);
```

One task returns all results in input order. Cancellation, timeout or failure
rolls back the entire group. With streaming enabled, consume `task.Events`
promptly. Each nonterminal delta contains one comma-separated ID per input,
with `-1` for a row that emitted nothing at that step.

## Continuous batching for independent BF16 requests

Use one consumer per session and a bounded queue owned by the caller. Producers
can await each item's `Completion` immediately after a successful write. An
available slot polls the queue synchronously on a CPU worker. Return null
immediately when empty. The worker retries between decoder steps while other
rows are active. When idle, the drain returns the total number taken, including
invalid and cancelled items. Each item can be transferred once.

```csharp
await using var runtime = model.CreateInferenceRuntime(new()
{
    MaxOperationStateBytes = 105L << 20, MaxRetainedInputBytes = 512 << 10
});
await using var session = runtime.CreateIndexTranslateContinuousSession(model, maxBatchSize: 3);
var queue = System.Threading.Channels.Channel.CreateBounded<IndexTranslateTranslationItem>(8);
var first = new IndexTranslateTranslationItem(new("The train arrives at noon."));
var second = new IndexTranslateTranslationItem(new("Hello, world!"));
await queue.Writer.WriteAsync(first);
await queue.Writer.WriteAsync(second);
queue.Writer.Complete();
while (await queue.Reader.WaitToReadAsync())
    await session.DrainAsync(() => queue.Reader.TryRead(out var item) ? item : null);
Console.WriteLine((await first.Completion).Text);
Console.WriteLine((await second.Completion).Text);
```

For 1, 2 or 3 slots allow 65, 85 or 105 MiB of operation state respectively,
plus 512 KiB of input per active drain. Omitting session options enables reuse
of cleared linear states up to the slot count. Supplying options uses their
explicit values and defaults. The append-only cache reserves each actual prompt
and all possible decoder inputs. A head that cannot fit occupies a free slot
until space becomes available or the session resets the drained cache.

A row finishes at EOS independently. Its `PeakBatchSize` records the largest
decoder group it participated in, with a minimum of one. Per-item cancellation
takes effect at fragment boundaries. Invalid inputs fail independently.
Cancelling the drain, disposing the session or a worker failure ends outstanding
transferred items. Already delivered results remain valid. Producers own
untransferred items, including cancellation, queue backpressure and cleanup
after consumer shutdown. A serving loop should keep reading until the queue
closes and must never block the worker inside the pull callback.

## CPU parallelism

Raise `EngineOptions.MaxCpuConcurrency` from its default of 1 to 4 to let BF16 or GGUF projections (including single-token K/V) and attention prefill on AVX2/FMA use spare CPU permits. `IndexTranslateTranslationSessionOptions.MaxProjectionThreads` defaults to 4 including the caller. Set it to 1 to disable intra-request parallelism. Full attention splits at least 16 query rows across workers sharing a read-only K/V prefix. Linear attention divides the 16 independent heads among up to four workers for prefill and incremental updates using the existing workspace. Each head processes its chunks in order.

This package loads the pinned text-only Index-Translate-2B BF16 export or its GGUF conversions
and translates independent requests with a model-owned C# tokenizer and native
C# neural computation. In the BF16 path all 320 neural weights remain mapped BF16. On AVX2 with FMA, projections
operate directly on mapped weights and retain the 256-element reduction order.
The linear attention path processes independent features together, with F64
products for prefill and rounded F32 products for incremental state updates.
In the AVX2 prefill path, the four convolution taps are unpacked by channel
into the existing tile. The two causal dot products share a packed key and
the state projections share widened values. Decode keeps the original
channel-major convolution history and uses two passes over each recurrent
state. Batch rows keep separate histories and recurrent states.
See the linear attention measurements（本地资料）
and earlier baseline（本地资料）.

Use `new ModelAdapterRegistry(IndexTranslateRuntime.Adapter)` explicitly when creating
`ModelLoader`. The source `qwen3_5` dispatch key cannot share a registry with another
adapter using that key. Shared solution, CLI and registry integration is deferred.

`IndexTranslateCodec.Prepare(model, text)` defaults to English → Chinese and 160 new
tokens. Source null, empty, or `auto` omits the source-language label. Target must be
one of the frozen 32 official codes. Matching uses qualified Python lowercase maps
without stripping. Arbitrary source-language names are excluded.

The request bound is strict Unicode and 65536 UTF8 bytes before Python stripping,
then at most 512 tokens in the entire formatted disabled-thinking chat prompt.
Maximum new tokens is 1–160 inclusive of EOS. Future whole length is prompt plus
generated IDs; forwarded/KV length is whole length minus one, at most 671.

`IndexTranslateTranslationProgram` runs in `InferenceRuntime`. The public factory
`runtime.CreateIndexTranslateTranslationSession(model)` creates a reusable async
session with six token-major Float32 KV layers, two heads of width 256, and capacity
`512 + MaxNewTokens - 1`. For example:

```csharp
await using var runtime = model.CreateInferenceRuntime();
await using var session = runtime.CreateIndexTranslateTranslationSession(model);
var task = session.Submit(new("Hello, world!"));
var completed = await task.Completion;
if (completed.Status == InferenceTaskStatus.Completed)
    Console.WriteLine(completed.Output!.Text);
```

Import `Maomi.LLM.Runtime.Inference` and `Maomi.LLM.Runtime.Models.Translation.IndexTranslate`.
`model.CreateIndexTranslateTranslationSession()` creates the synchronous convenience
facade; call `Run(new("Hello, world!"))`. It owns one Core runtime and reusable session
and uses the model's shared CPU scheduler. Synchronous waits reject calls holding
that scheduler's CPU permit. Shutdown preserves Core's own-operation guards and
starts on the default scheduler with the synchronization context temporarily cleared.

Every request resets an idle session to a new independent sequence. Busy and a
caller's `ExpectedRevision` are checked against the pre-reset snapshot. An already
cancelled token is rejected before reset. A later admission failure can leave a new
revision and empty sequence; read `Snapshot` before retrying. No conversation history,
glossary, sampling, beam search, arbitrary checkpoint or multimodal support is exposed.
Manual Core composition must use the bound model, an empty cache, and exactly the
factory's geometry and Float32 format. Core exposes no public cache geometry query;
the program checks identity/cache presence/empty state but cannot validate that
manual layout precondition. Prefer the factory.

For repeated independent translations, the synchronous and asynchronous factories
accept the same settings. State and KV reuse are disabled by default.

```csharp
using var reusable = model.CreateIndexTranslateTranslationSession(new()
{
    ReuseLinearState = true,
    MaxRetainedLinearStates = 4,
    RetainedKvBlocks = 3
});
```

`ReuseLinearState` lets each request borrow a cleared array pair from the model.
Overlapping operations own separate arrays. `MaxRetainedLinearStates` defaults
to one and accepts 1 through 4. A request returns its cleared pair only when the
shared idle count is below its limit. A smaller setting does not evict entries
from other sessions. Pairs are allocated on demand, each within 20 MiB of the
existing model allowance. The last model lease releases the pool after closure.
`RetainedKvBlocks` lets the factory keep up to that many existing blocks on
each reset of the same session. Each full block holds 16 tokens and charges
384 KiB of K/V data plus metadata. Reset clears keys, values and token IDs.
Retained blocks still consume budget after a failed submission. Manual Core
callers control their own resets. See the allocation measurements（本地资料）.

Prefill uses the original chunk64 gated-delta rule in one cooperative, non-preemptive
fragment. Decoder fragments yield after each complete input token; publication is a
separate fragment. Bounded loops and kernels check cancellation. Streaming deltas
are decimal sampled token IDs, including EOS; Core emits the terminal event with a
null delta. They do not promise incrementally decoded translated text. Publication
decodes the complete generated sequence and applies official cleanup once.

Ordinary norms use `(1 + weight)`; the linear gated norm uses direct weight then
SiLU(z). Full attention extracts per-head interleaved Q/gate, normalizes Q/K before
rotating only the first 64 channels, and stores rotated K/raw V in Core. GQA groups
four query heads per KV head. Each operation exclusively owns 1,769,472 bytes of
Float32 convolution history and 18,874,368 bytes of recurrent state for 18 layers.
The arrays are acquired only on admitted CPU execution, survive decoder yields,
and are cleared before release on every exit, ahead of the commit decision. Transient activations,
projection tiles, chunk matrices and one gathered KV layer use 40,678,524 bytes of
Core scratch. Operation allowance is 64 MiB, covering the linear arrays, headers,
bounded codec preparation and output/history overlap; internal numerical diagnostics
declare 96 MiB to cover a second fresh linear state. Queue admission reserves these
allowances without allocating the large arrays or renting the arena.

Greedy selection considers all 248320 rows with lowest-ID ties and no repetition
penalty. Natural stops are 248044 or 248046. The final allowed slot always forces
248044 and marks `ForcedEos`/`ReachedTokenLimit`, even if raw selection was already
an EOS. That final sample is never forwarded. `TokenIds` includes the entire prompt;
`GeneratedTokenIds` excludes it. Result text and ID snapshots own immutable copies
that survive reuse and task/session/runtime/model teardown.

NFC is implemented from frozen Rust decomposition, combining-class ranks,
composition and algorithmic Hangul, with stable sorting of combining segments.
Under the raw input ceiling the exact maximum NFC result is 196608 UTF8 bytes;
the independent 262144 normalization guard is unreachable. Repeated U+1D1C0 is
the source-qualified maximum witness. A direct helper test exercises that guard
without claiming an admissible normalized-overflow request.

The effective Qwen2 Split/ByteLevel BPE descriptor is used; the original source JSON
has a different regex and string-form merges. All 256 bytes exist. There are 247587
unique ranked pairs/outputs and 457 unmerged base spellings (256 byte spellings and
201 multicharacter spellings). Added-token matching precedes NFC. Decode joins bytes
after filtering 21 special IDs; 12 nonspecial added IDs survive. All 243 padded IDs
248077–248319 are valid and decode empty. Negative IDs and IDs ≥248320 reject.
`CleanOutput` separately applies official Python-strip/first-closing-think cleanup.

Profiles retain tensor metadata and slots. All tokenizer/NFC/category/case/language,
prompt and position data belongs to disposable loaded constants after resident
admission. The 541 MiB resident allowance covers 432 MiB for constants and
construction overlap, up to four 20 MiB idle pairs and 29 MiB for two template
snapshots. Validation reserves 8 MiB.
Neural weights remain mapped. These are controlled
reserves, separate from measured managed allocations and process working set. Legacy
session workspace remains zero. Task 3 numerical and focused lifecycle evidence is
kept under `artifacts/marian-inference-migration/20261209-01a25999/community-native/index/network`.
Full 60-case native quality, joint maximum capacity, multiple-worker fairness/races,
scalar/NativeAOT, public standalone consumers and performance qualification are
separate Task 4 gates.

`model.CountIndexTranslateInputTokens(new("Save changes?", "en", "zh"))`
counts the complete disabled-thinking chat prompt and enforces its input limits.
On AVX2/FMA a snapshot holds at most 32 source-free instruction tokens. Reuse
requires exact agreement with the prefix of the tokenized request. Six layers
restore full attention KV. The other 18 replay QKV, A and B projections through
the request's convolution and chunk-64 attention to keep the reduction boundaries
and recurrent state local to that request.
