# Maomi.LLM.Runtime.Decision.VerdictSmall

`VerdictSmallRuntime.Load` and `CreateEngineOptions()` default to `Math.Min(4, Environment.ProcessorCount)` CPU permits per scheduler. Use `VerdictSmallRuntime.CreateEngineOptions() with { MaxCpuConcurrency = 1 }` with a model loader for serial execution. The session factories borrow spare permits for large projections. A standalone `VerdictSmallProgram(kernels)` stays serial. On Windows 11 hybrid CPUs the model temporarily prefers performance cores during synchronous compute when the process has unrestricted affinity and the host has no selected CPU sets.

The Verdict engine options enable `CpuKernels.AllowFp32Accumulation`. On AVX2/FMA, projections process six tokens and sixteen output channels at a time. The first eligible call packs the 72 projection matrices on demand. These 81 MiB of read-only FP32 panels fit within the model's 512 MiB constants allowance and are shared across its sessions. The model uses a separate transient layout for sequences of 32 tokens or more during attention. FP32 softmax, value reduction, GELU and normalization can change the last digits of scores. For the previous reduction order, pass `VerdictSmallRuntime.CreateEngineOptions() with { CpuKernels = new() { AllowFp32Accumulation = false } }` to the loader.

Verdict uses six hidden-width blocks plus one attention score per token. The maximum task workspace is 4,720,640 bytes. The encoder packs complete sequences up to 512 total tokens for shared linear projections. Positions, attention, pooling and traces stay local to each sequence. AVX2 workers split output columns and process GELU in independent ranges. For sequences of 4–512 tokens on AVX2, attention packs one head into the released normalization buffer. Shorter sequences and scalar CPUs use the existing segment attention path. The legacy ten-block descriptor remains a conservative bound.

Closed pure C# CPU decision module for `Manav2op/verdict-small` at revision `085a41e0ea269f00483dd202a286cfb68f7aa63a`. This is a 12-layer, 384-wide BERT encoder with its own 250037-row vocabulary binding and frozen SentencePiece/Unigram tokenizer. It is not interchangeable with six-layer MiniLM, generic BERT, or JevEmbed.

Production loads the independently verified, exactly expanded F32 GGUF `models/verdict-small/verdict-small-maomi-f32.gguf`. Original safetensors/tokenizer files remain intact. No Python, ONNX, native inference framework or downloads run inside the package. The offline export/reference procedure and actual qualification are recorded in `docs/models/community-decision-models-2026-12-09.md`.

```csharp
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Decision;
using Maomi.LLM.Runtime.Models.Decision.VerdictSmall;

var loader = new ModelLoader(VerdictSmallRuntime.CreateEngineOptions(),
    adapters: new ModelAdapterRegistry(VerdictSmallRuntime.Adapter));
using var cpu = loader.CpuScheduler;
using var model = loader.Load(@"models\verdict-small\verdict-small-maomi-f32.gguf");
await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 2, MaxSessions = 4 });
await using var session = model.CreateVerdictSmallInferenceSession(runtime);
var request = DecisionRequest.Choose("I was billed twice; please refund the duplicate.", "Classify the request.",
    new[] { new DecisionOption("billing", "Payments and refunds"), new DecisionOption("technical", "Errors and outages") });
var completed = await session.Submit(DecisionWork.Run(request)).Completion;
```

`CreateVerdictSmallSession()` provides synchronous Run/Choose/Score/Noul/Tokenize and Submit over the same Core path. Each task embeds the state once with `query: `, embeds options with `passage: ` and the native question rendering, mean-pools and twice L2-normalizes, then scores cosine×20 and softmax. It yields between packed groups in one operation; no nested sessions/tasks, previous-request cache or persistent KV. Scores are categorical distributions/expected levels, not JevOS PAV thresholds. Confidence is a probability, not a newly fitted calibration guarantee.

Current input support: <=8 questions/26 choice options/10 score levels; state<=32768 UTF8 bytes. State uses the fixed upstream JSON renderer and 504-token windows/453-token stride with decode/re-encode and mean/re-normalize aggregation. Individual option encoder inputs retain the 512-token limit. AVX2 attention divides each sequence's 12 heads among up to four workers. A single sequence of at least 32 tokens can also use these workers. VerdictSmallState.Render(JsonElement)/Request exposes structured state. No cross-request cache or KV is created.

Load also accepts the exact original F32 model.safetensors with frozen config/tokenizer companion hashes and complete-file model SHA validation. Original files remain intact. Core owns input-dependent allowance, zero-workspace Tokenize, bounded task arenas, CPU/cancellation and result ownership. See docs/models/community-decision-integration-2026-12-09.md for current implementation, compatibility and executed qualification; the earlier report remains historical.
