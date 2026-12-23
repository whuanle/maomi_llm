# Maomi.LLM.Runtime.Translation.Hunyuan

Load the original Hy-MT3 checkpoint with `HunyuanTranslationRuntime.Load("models/hy-mt3-1.8b/model.safetensors")`. Keep the catalog revision's `config.json` and `tokenizer.json` beside it. The 354 BF16 tensors are mapped directly. The following export checks apply to the older deployment format.

Pure C# CPU inference for the pinned `tencent/Hy-MT3-1.8B`
revision `3e6f986e50bc409f31168973183bf653b236174d` Maomi BF16 export and its Q8_0, Q4_K and Q4_K_M GGUF conversions.

Register `HunyuanTranslationRuntime.Adapter` in an explicit Core
`ModelAdapterRegistry`. Exported BF16 loading validates the closed effective config, pinned
export manifest, complete 360-tensor directory (354 BF16 neural tensors and six
auxiliaries), unique 1,791,080,448 neural elements, and all auxiliary SHA-256
digests. Use Core's `ExpectedModelSha256` to verify complete weight bytes against
`487d821908d88bb41a4c940cd4695b791ecd92430b0600a1a3a0dcf321266cbb`.
The output head is tied to the single mapped embedding tensor. No neural F32
matrix copies are created.

## Standalone GGUF export

The same adapter accepts the model-specific `maomihunyuan` GGUF profile
produced by [export_hunyuan_gguf.py](../../tools/model-export/export_hunyuan_gguf.py).
Use Python 3.11+ with gguf 0.19.0 and NumPy 1.26.4. Supply the pinned BF16
export directory containing `model.safetensors`, `config.json` and
`export-manifest.json`. The converter verifies all three source hashes and
refuses to overwrite a destination file.

```powershell
python tools/model-export/export_hunyuan_gguf.py $bf16Directory $outputDirectory --formats Q8_0 Q4_K Q4_K_M
```

Load `q8_0.gguf`, `q4_k.gguf` or `q4_k_m.gguf` as the model path in the example
below. The GGUF contains the configuration, source manifest and all six
auxiliaries. It has 225 quantized 2D matrices and 129 F32 norm
vectors expanded from BF16. The tied embedding also serves as the output
projection. Use the generated file's own SHA-256 for full-file verification.
The manifest identifies the source and schema, and does not authenticate the
quantized matrix data. Our Q4_K_M layout uses Q6_K for the tied vocabulary, V and FFN down
projections and Q4_K for the remaining matrices. Generic llama.cpp files
are outside this profile.

On AVX2/FMA CPUs one-token generation computes directly from mapped
Q8_0, Q4_K or Q6_K blocks. For two or three input rows and an even number of
output columns, the 6144-wide Q8_0 down projection decodes each block once and
reuses it across rows in registers. Other multi-row projections use panels of four output columns per worker,
using at most 96 KiB for the decoded panel plus up to 28 bytes for AVX2/FMA alignment.
Each request uses its own projection dispatcher. GGUF uses the same
MaxProjectionThreads and CPU permit limits as the BF16 path. The model
runtime keeps the full-precision activations, cache and tokenizer unchanged.
See the four-format comparison（本地资料）
for quality limits, the Q4_K measurements（本地资料）
and the Q8_0 and Q6_K results（本地资料）.
The long-prompt measurements（本地资料）
cover row tiling and parallel gate/up projections for GGUF.

## CPU parallelism

Set `EngineOptions.MaxCpuConcurrency` on the loader to grant compute permits.
The default of 1 preserves serial execution. A single inference worker can use
additional spare permits for AVX2/FMA projections including single-token
K/V and for causal attention with at least 16 query rows. Attention workers
read the same K/V prefix and write disjoint rows. The per-session
`MaxProjectionThreads` limit includes the calling worker and defaults to 4.
Use 1 to disable intra-request parallelism while retaining independent sessions.
The host controls affinity. The library leaves process and thread masks unchanged.

The projection dispatcher belongs to one request and is reused across its layers.
To reduce allocations for repeated requests on a warm session, set
`HunyuanTranslationSessionOptions.RetainedKvBlocks` to a small positive limit.
For example, 2 can reuse up to 32 cached token positions (4 MiB plus metadata).
Before the next independent translation the session clears all retained keys,
values and token IDs. No prompt or sequence history carries over. Blocks remain
charged to the session even if the next submission is rejected. The default
of 0 releases the blocks on reset. Retention does not reduce the size of the
model or guarantee lower latency.

```csharp
var loader = new ModelLoader(new() { MaxControlledBytes = 6L << 30, MaxCpuConcurrency = 6 },
    adapters: new ModelAdapterRegistry(HunyuanTranslationRuntime.Adapter));
using var scheduler = loader.CpuScheduler;
using var model = loader.Load(modelPath);
using var session = model.CreateHunyuanTranslationSession(new() { MaxProjectionThreads = 6 });
var result = session.Run(new("Hello, world!"));
```

## Explicit batched decoding

For two or three independent requests already waiting on one loaded model,
create a batch session on the inference runtime. A normal session never waits
to fill a batch. Both APIs accept the same translation session options.

```csharp
await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1 });
await using var batch = runtime.CreateHunyuanTranslationBatchSession(model);
var task = batch.Submit([
    new HunyuanTranslationRequest("The train arrives at noon."),
    new HunyuanTranslationRequest("Please take the next bus to the airport.")
]);
var completed = await task.Completion;
if (completed.Status != Maomi.LLM.Runtime.Inference.InferenceTaskStatus.Completed)
    throw new InvalidOperationException(completed.Error?.Message);
foreach (var translation in completed.Output!)
    Console.WriteLine(translation.Text);
```

The batch owns one task and one 35,192,832-byte workspace. Allow 33 MiB of
operation state plus input, stream and KV memory. The cache grows on demand
with the sum of the input and decoded positions across all rows. A full block
holds 16 positions. The retention limit applies to the entire batch session.
Each submission resets the session. Only one submission can be active.

Prefill runs in input order. At each decoding step the remaining rows share
the mapped projections, with independent RoPE positions, key/value histories,
penalties, language pairs and EOS decisions. Shorter rows leave the computation
when finished. The result list preserves submission order. Cancellation,
timeouts and failures roll back all rows together. Choose independent sessions
when requests need separate cancellation or immediate final results.

With `Streaming = true`, consume `task.Events` as it runs. Each nonterminal
delta has one comma-separated token ID per original input. The placeholder
`-1` means no token on this step, including rows waiting for prefill or
already complete. Deltas are provisional until successful completion.

This stage provides model-owned parsed byte BPE, actual added-token special
flags, frozen Unicode scalar ranges, prompt/language metadata and the source's
bounded 672-row F32 RoPE tables. Core admits 2 MiB validation allowance and a
conservative 201 MiB constants allowance before constructing these tables. The
constants allowance includes source JSON bytes, parsed JSON DOMs, all strings,
decode byte tables, merge maps, trie, construction overlap and RoPE. It is an
accounting upper allowance, not a measured RSS promise. Descriptors retain only
small tensor bindings and slot metadata. Closing the model and final lease
releases owned constants.

`model.CountHunyuanInputTokens(new("Save changes?", "en", "zh"))` counts the
formatted prompt and applies the same 512-token limit as a translation request.
On AVX2/FMA the model can retain two source-free instruction prefixes of at most
32 tokens each. Their rotated keys and values use up to 8 MiB within a 9 MiB
allowance. Each prefill checks the complete token prefix before copying it into
that request's own cache. A concurrent writer or a different boundary token
causes an ordinary full prefill.

The internal codec accepts strict Unicode, preserves identity normalization and
source added literals, and bounds raw source at 65,536 UTF-8 bytes. The original
262,144-byte normalized source bound cannot be reached under identity
normalization and this raw cap. Language codes are case sensitive; source and
target must both belong to the 102-language inventory. The complete rendered
`BOS + USER + English instruction + ASSISTANT` prompt is encoded together and
bounded at 512 IDs. Standalone source IDs and full prompt IDs have distinct
counts. No padding mask is inferred from literal token IDs. Pair ranks govern
BPE merges; the source's missing CR byte is dropped during BPE after ordered
scalar pretokenization. Decode joins bytes across skipped actual specials and
preserves nonspecial added literals.

`HunyuanTranslationProgram` implements the 32-layer causal network using mapped
BF16 or quantized weights, bounded F32 projection tiles and F32 activations/KV. RMSNorm uses
the learned weights directly. Full-width rotate-half RoPE precedes shared
per-head Q/K RMSNorm. Contiguous groups of four Q heads share each KV head.
The SiLU gate multiplies the up projection; the final head uses the embedding
weights. All literal control and padding IDs are ordinary unmasked inputs.
No external inference backend is used.

Create a reusable task facade with `runtime.CreateHunyuanTranslationSession(model)`
and call `Submit(new HunyuanTranslationRequest(source))`. Default source/target
codes are `en`/`zh`. The `LoadedModel.CreateHunyuanTranslationSession()` overload
owns one Core runtime/session and provides synchronous `Run`. It refuses a
blocking wait while the current thread holds the model's CPU permit. All
leases, writer ownership, TaskIds, CPU admission, timeout/cancellation and
transaction commits/rollback belong to Core. No legacy ModelSession is created.

Every independent request resets the idle Core session. Busy and stale
ExpectedRevision reject before reset. ExpectedRevision refers to the pre-reset
snapshot; if admission fails after reset, read Snapshot before retrying because
revision and sequence have changed. Manual program composition requires an empty
token-major F32 cache with 32 layers, four heads, width 128 and capacity at least
`512 + MaxNewTokens - 1`; the program cannot introspect a manually supplied layout.

Prefill is one cooperative fragment. Each full decoder input yields, and a
separate publication fragment decodes and copies the final result.
Streaming nonterminal `Delta` values contain invariant-culture decimal token IDs,
including EOS; they are not decoded text fragments. Core's terminal event has a
null delta. Cancellation
is checked inside kernels and loops; scheduling is not preemptive. Workspace is
shared across phases. Query, attention and gathered K/V storage is reused for
the two feed-forward matrices after the attention residual has been applied.
The AVX2/FMA projection reads BF16 directly with continuous F32 accumulation.
See CPU measurements（本地资料）.
The 32 MiB operation-state allowance covers tokenizer temporaries, bounded strings,
ID/history arrays and result construction overlap; neural activations/KV use
Core scratch/cache only. Core's full KV payload is separate and token-major.

`MaxNewTokens` is 1..160 including EOS. Repetition penalty 1.05 applies once per
distinct ID across prompt plus generated history; greedy ties select the lowest
ID. The final allowed generated position always applies forced EOS and records
`ForcedEos`/`ReachedTokenLimit`, including when the natural choice was already EOS.
Natural EOS otherwise ends immediately. `TokenIds` contains the whole prompt and
generation; `GeneratedTokenIds` excludes the whole prompt. Source/input counts
are separate. `CacheCount` is actual forwarded input count: the final sampled
token is not forwarded. Results own immutable snapshots surviving all disposal.

Task 1–4 independent SPEC and QUALITY reviews passed. Native AVX2 reproduced
all 60 frozen complete outputs, including 56 truth requests and four multilingual
parity-only rows. Original 48-row BLEU/chrF remain 45.124219261780404 /
40.28506916289529; all eight boundary checks passed. Both AVX2 and scalar passed
43 numerical checkpoints at the unchanged .003 maximum-absolute gate. Real
512-prompt/160-generated/671-KV capacity, cancellation/deadline/rollback, queue,
stream and lifetime checks passed. Separate public JIT and portable Windows x64
AOT consumers passed Hello limit=1 and full FLORES 0001. A full 60-row scalar or
AOT corpus was not run. The shared-CPU benchmark has only three warm samples;
there is no premigration native baseline or stable-speedup claim.

The exact per-admitted-task scratch claim is 35,192,832 bytes (including queued
and yielded tasks), plus a 32 MiB operation-state allowance and separate Core
KV/input/metadata accounting. Scratch is rented lazily and may remain pooled
until runtime disposal. Final zero means controlled ledgers after all owners
close, not zero process RAM. The maximum 671-input KV payload is 87,949,312 bytes
before page and metadata overhead. Encoder output and cross KV do not exist in
this causal model.

The repository migration document `docs/migrations/Maomi.LLM.Runtime.Translation.Hunyuan.md`
contains complete copyable, executed public examples for the Core factory,
synchronous facade and manual Core composition, exact model/reference hashes,
commands, measured results, limitations and shared-integration handoff. Examples
use a 6 GiB loader budget, explicit adapter registry, expected model SHA, public
workspace/state declarations, correct KV geometry and async disposal.
`tests/Maomi.LLM.Hunyuan.PublicConsumer/README.md` and
`benchmarks/Maomi.LLM.Hunyuan.Benchmarks/README.md` document standalone invocation.

Task 4 evidence remains immutable under
`artifacts/marian-inference-migration/20261209-01a25999/community-native/hunyuan/acceptance`.
Task 5 `delivery` preserves this README's qualified old preimage and maps its old
hash to the final documentation without rewriting old receipts. Final delivery
review status is recorded separately there. Shared solution/CI/test routes,
pack/version alignment, CLI/registry and central documentation registration are
main-chat integration work; this package has not been published. Hunyuan is the
third new model after M2M100 and SMALL-100; Plamo and Index remain future work.
