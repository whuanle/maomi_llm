# Maomi.Runtime.Decision.VerdictSmall

With `EngineOptions.MaxCpuConcurrency` above one, the session factories let AVX2 projections of at least nine rows borrow spare CPU permits. Up to four workers including the caller share the mapped weights and write separate token rows. Constructing `VerdictSmallProgram` directly from a kernel dispatch keeps the original serial policy. See the single-request and four-session results（本地资料）.

Verdict uses six hidden-width blocks plus one attention score per token. The maximum task workspace is 4,720,640 bytes. GELU stages one 6,144-byte row on the stack. For sequences of 12–512 tokens on AVX2, attention packs one head into the released normalization buffer. Shorter sequences and scalar CPUs use the existing segment attention path. The legacy ten-block descriptor remains a conservative bound.

Closed pure C# CPU decision module for `Manav2op/verdict-small` at revision `085a41e0ea269f00483dd202a286cfb68f7aa63a`. This is a 12-layer, 384-wide BERT encoder with its own 250037-row vocabulary binding and frozen SentencePiece/Unigram tokenizer. It is not interchangeable with six-layer MiniLM, generic BERT, or JevEmbed.

Production loads the independently verified, exactly expanded F32 GGUF `G:/models/maomi-bench/verdict-small/verdict-small-maomi-f32.gguf`. Original safetensors/tokenizer files remain intact. No Python, ONNX, native inference framework or downloads run inside the package. The offline export/reference procedure and actual qualification are recorded in `docs/models/community-decision-models-2026-12-09.md`.

```csharp
using Maomi.Runtime;
using Maomi.Runtime.Extensibility;
using Maomi.Runtime.Models.Decision;
using Maomi.Runtime.Models.Decision.VerdictSmall;

var loader = new ModelLoader(VerdictSmallRuntime.CreateEngineOptions(),
    adapters: new ModelAdapterRegistry(VerdictSmallRuntime.Adapter));
using var cpu = loader.CpuScheduler;
using var model = loader.Load(@"G:\models\maomi-bench\verdict-small\verdict-small-maomi-f32.gguf");
await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 2, MaxSessions = 4 });
await using var session = model.CreateVerdictSmallInferenceSession(runtime);
var request = DecisionRequest.Choose("I was billed twice; please refund the duplicate.", "Classify the request.",
    new[] { new DecisionOption("billing", "Payments and refunds"), new DecisionOption("technical", "Errors and outages") });
var completed = await session.Submit(DecisionWork.Run(request)).Completion;
```

`CreateVerdictSmallSession()` provides synchronous Run/Choose/Score/Noul/Tokenize and Submit over the same Core path. Each task embeds the state once with `query: `, embeds options with `passage: ` and the native question rendering, mean-pools and twice L2-normalizes, then scores cosine×20 and softmax. It yields between independent encoder passes in one operation; no nested sessions/tasks, previous-request cache or persistent KV. Scores are categorical distributions/expected levels, not JevOS PAV thresholds. Confidence is a probability, not a newly fitted calibration guarantee.

Current input support: <=8 questions/26 choice options/10 score levels; state<=32768 UTF8 bytes. State uses the fixed upstream JSON renderer and 504-token windows/453-token stride with decode/re-encode and mean/re-normalize aggregation. Individual option encoder inputs retain the512-token gate. VerdictSmallState.Render(JsonElement)/Request exposes structured state. No cross-request cache or KV is created.

Load also accepts the exact original F32 model.safetensors with frozen config/tokenizer companion hashes and complete-file model SHA validation. Original files remain intact. Core owns input-dependent allowance, zero-workspace Tokenize, bounded task arenas, CPU/cancellation and result ownership. See docs/models/community-decision-integration-2026-12-09.md for current implementation, compatibility and executed qualification; the earlier report remains historical.
